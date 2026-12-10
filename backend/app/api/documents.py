from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile, status
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.session import get_db
from app.models.document import Document
from app.models.nlp_analysis import NLPAnalysis
from app.schemas.document import DocumentList, DocumentRead, DocumentStats, ExtractedPage, ExtractedTextRead
from app.services.pdf_service import safe_storage_path, store_pdf
from app.services.semantic.indexing import is_index_active

router = APIRouter(prefix="/api/documents", tags=["documents"])


def as_read(document: Document) -> DocumentRead:
    return DocumentRead.model_validate(document)


@router.post("/upload", response_model=DocumentRead, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    title: str | None = Form(default=None, max_length=500),
    category: str | None = Form(default=None, max_length=120),
    db: Session = Depends(get_db),
):
    return await store_pdf(file, db, title, category)


@router.get("/stats", response_model=DocumentStats)
def document_stats(db: Session = Depends(get_db)):
    total = db.scalar(select(func.count()).select_from(Document)) or 0
    processed = db.scalar(select(func.count()).select_from(Document).where(Document.processing_status == "completed")) or 0
    awaiting = db.scalar(select(func.count()).select_from(Document).where(Document.processing_status.in_(["pending", "processing"]))) or 0
    errors = db.scalar(select(func.count()).select_from(Document).where(Document.processing_status == "failed")) or 0
    no_text = db.scalar(select(func.count()).select_from(Document).where(Document.processing_status == "no_text")) or 0
    nlp_status_counts = dict(db.execute(
        select(NLPAnalysis.status, func.count()).group_by(NLPAnalysis.status)
    ).all())
    recent = db.scalars(select(Document).order_by(Document.created_at.desc()).limit(5)).all()
    return DocumentStats(
        total_documents=total,
        processed_documents=processed,
        awaiting_extraction=awaiting,
        extraction_errors=errors,
        no_text_documents=no_text,
        nlp_completed=nlp_status_counts.get("completed", 0),
        nlp_completed_with_warnings=nlp_status_counts.get("completed_with_warnings", 0),
        nlp_processing=nlp_status_counts.get("processing", 0),
        nlp_failed=nlp_status_counts.get("failed", 0),
        recent_documents=[as_read(item) for item in recent],
    )


@router.get("", response_model=DocumentList)
def list_documents(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    search: str | None = Query(default=None, max_length=255),
    category: str | None = Query(default=None, max_length=120),
    processing_status: str | None = Query(default=None, max_length=30),
    sort: Literal["newest", "oldest"] = "newest",
    db: Session = Depends(get_db),
):
    query = select(Document)
    count_query = select(func.count()).select_from(Document)
    if search and search.strip():
        term = f"%{search.strip()}%"
        search_filter = or_(Document.title.ilike(term), Document.original_filename.ilike(term))
        query = query.where(search_filter)
        count_query = count_query.where(search_filter)
    if category:
        query = query.where(Document.category == category)
        count_query = count_query.where(Document.category == category)
    if processing_status:
        query = query.where(Document.processing_status == processing_status)
        count_query = count_query.where(Document.processing_status == processing_status)
    order = Document.created_at.desc() if sort == "newest" else Document.created_at.asc()
    items = db.scalars(query.order_by(order, Document.id.asc()).offset(offset).limit(limit)).all()
    return DocumentList(items=[as_read(item) for item in items], total=db.scalar(count_query) or 0, offset=offset, limit=limit)


@router.get("/{document_id}/text", response_model=ExtractedTextRead)
def get_document_text(
    document_id: str,
    page_number: int | None = Query(default=None, ge=1),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=10, ge=1, le=100),
    db: Session = Depends(get_db),
):
    document = db.get(Document, document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    path = safe_storage_path(document.extracted_text_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail="Stored extracted text is unavailable") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail="Stored extracted text could not be read") from exc
    all_pages = payload.get("pages", [])
    if page_number is not None:
        if page_number > document.page_count:
            raise HTTPException(status_code=404, detail="Page not found")
        page_slice = [page for page in all_pages if page.get("page_number") == page_number]
        result_offset, result_limit = page_number - 1, 1
    else:
        page_slice = all_pages[offset:offset + limit]
        result_offset, result_limit = offset, limit
    return ExtractedTextRead(
        document_id=document.id,
        page_count=document.page_count,
        text_available=bool(payload.get("text_available")),
        message=payload.get("message"),
        pages=[ExtractedPage.model_validate(page) for page in page_slice],
        offset=result_offset,
        limit=result_limit,
    )


@router.get("/{document_id}", response_model=DocumentRead)
def get_document(document_id: str, db: Session = Depends(get_db)):
    document = db.get(Document, document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    return as_read(document)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: str, db: Session = Depends(get_db)):
    document = db.get(Document, document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    if is_index_active(document_id):
        raise HTTPException(status_code=409, detail="Wait for semantic indexing to finish before deleting this document.")

    file_paths = [safe_storage_path(document.file_path), safe_storage_path(document.extracted_text_path)]
    trash = settings.active_storage_dir / ".trash"
    trash.mkdir(parents=True, exist_ok=True)
    quarantined: list[tuple[Path, Path]] = []
    try:
        for source in file_paths:
            if source.exists():
                target = trash / f"{document.id}-{source.name}"
                os.replace(source, target)
                quarantined.append((source, target))
        db.delete(document)
        db.commit()
    except Exception as exc:
        db.rollback()
        for source, target in reversed(quarantined):
            if target.exists():
                source.parent.mkdir(parents=True, exist_ok=True)
                os.replace(target, source)
        raise HTTPException(status_code=500, detail="Could not delete document safely") from exc

    for _, target in quarantined:
        target.unlink(missing_ok=True)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
