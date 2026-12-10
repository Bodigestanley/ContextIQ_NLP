from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Response, status
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.database.session import SessionLocal, get_db
from app.models.document import Document
from app.models.semantic import SemanticChunk, SemanticIndexJob
from app.schemas.semantic import (
    SemanticChunkRead,
    SemanticChunksRead,
    SemanticIndexRead,
    SemanticIndexRequestResponse,
    SemanticModelStatus,
    SemanticSearchRequest,
    SemanticSearchResponse,
    SemanticSearchResult,
)
from app.services.semantic.embeddings import EmbeddingModelUnavailable, embed_texts, model_is_cached, model_version
from app.services.semantic.indexing import SemanticIndexError, is_index_active, job_status, schedule_index, source_hash
from app.services.semantic.retrieval import retrieve_chunks

router = APIRouter(prefix="/api/semantic", tags=["semantic search"])


def _document_or_404(document_id: str, db: Session) -> Document:
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@router.get("/indexes")
def list_semantic_indexes(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=100),
    db: Session = Depends(get_db),
):
    total = db.scalar(select(func.count()).select_from(Document)) or 0
    rows = db.execute(
        select(Document, SemanticIndexJob)
        .outerjoin(SemanticIndexJob, SemanticIndexJob.document_id == Document.id)
        .order_by(Document.created_at.desc(), Document.id.asc())
        .offset(offset)
        .limit(limit)
    ).all()
    items = []
    stale = False
    for document, job in rows:
        was_running = bool(job and job.status in {"pending", "indexing"})
        state = job_status(job, document.id)
        stale |= bool(was_running and job and state["status"] == "failed")
        current = bool(
            job
            and state["status"] == "indexed"
            and job.embedding_model == model_version()
            and job.source_hash == source_hash(document.extracted_text or "")
        )
        items.append({
            "document_id": document.id,
            "title": document.title,
            "original_filename": document.original_filename,
            "processing_status": document.processing_status,
            "has_extracted_text": document.has_extracted_text,
            "status": state["status"],
            "embedding_model": state["embedding_model"],
            "chunk_count": job.chunk_count if current else 0,
            "is_current": current,
            "error_message": state["error_message"],
        })
    if stale:
        db.commit()
    return {"items": items, "total": total, "offset": offset, "limit": limit}


@router.get("/model-status", response_model=SemanticModelStatus)
def semantic_model_status():
    cached = model_is_cached()
    return SemanticModelStatus(
        model=model_version(),
        cached=cached,
        state="available" if cached else "not_downloaded",
        message="Local CPU model is cached." if cached else "Model is not cached. Index a document while online to download it once.",
    )


def _queue_index(document_id: str, force: bool, background_tasks: BackgroundTasks, db: Session):
    document = _document_or_404(document_id, db)
    factory = sessionmaker(
        bind=db.get_bind(),
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
        info={"contextiq_owner_id": db.info.get("contextiq_owner_id")} if db.info.get("contextiq_owner_id") else None,
    )
    try:
        result, queued = schedule_index(document, db, background_tasks, factory, force=force)
    except SemanticIndexError as exc:
        message = str(exc)
        code = 409 if "already running" in message else 422
        raise HTTPException(status_code=code, detail=message) from exc
    return result, queued


@router.post("/index/{document_id}", response_model=SemanticIndexRequestResponse, status_code=status.HTTP_202_ACCEPTED)
def index_document(
    document_id: str,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    result, queued = _queue_index(document_id, False, background_tasks, db)
    result["message"] = "Indexing queued." if queued else "This document is already indexed for its current text and model."
    return result


@router.post("/reindex/{document_id}", response_model=SemanticIndexRequestResponse, status_code=status.HTTP_202_ACCEPTED)
def reindex_document(
    document_id: str,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    result, queued = _queue_index(document_id, True, background_tasks, db)
    result["message"] = "Re-indexing queued." if queued else "Indexing queued."
    return result


@router.get("/index/status/{document_id}", response_model=SemanticIndexRead)
def get_index_status(document_id: str, db: Session = Depends(get_db)):
    _document_or_404(document_id, db)
    job = db.get(SemanticIndexJob, document_id)
    result = job_status(job, document_id)
    if job is not None and job.status == "failed" and result["status"] == "failed":
        db.commit()
    return result


@router.get("/documents/{document_id}/index")
def get_document_index(document_id: str, db: Session = Depends(get_db)):
    document = _document_or_404(document_id, db)
    job = db.get(SemanticIndexJob, document_id)
    result = job_status(job, document_id)
    if job is not None and result["status"] == "failed":
        db.commit()
    count = db.scalar(select(func.count()).select_from(SemanticChunk).where(
        SemanticChunk.document_id == document_id,
        SemanticChunk.embedding_model == result["embedding_model"],
        SemanticChunk.embedding_status == "indexed",
        SemanticChunk.source_hash == (job.source_hash if job else ""),
    )) or 0
    is_current = bool(
        job
        and result["status"] == "indexed"
        and job.embedding_model == model_version()
        and job.source_hash == source_hash(document.extracted_text or "")
    )
    return {**result, "is_current": is_current, "chunk_count": count if is_current else 0}


@router.get("/documents/{document_id}/chunks", response_model=SemanticChunksRead)
def get_document_chunks(
    document_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    _document_or_404(document_id, db)
    job = db.get(SemanticIndexJob, document_id)
    state = job_status(job, document_id)
    if job is not None and state["status"] == "failed":
        db.commit()
    if not job or state["status"] != "indexed" or job.embedding_model != model_version():
        return SemanticChunksRead(document_id=document_id, status=state["status"], total=0, offset=offset, limit=limit, items=[])
    query = select(SemanticChunk).where(
        SemanticChunk.document_id == document_id,
        SemanticChunk.embedding_model == job.embedding_model,
        SemanticChunk.embedding_status == "indexed",
        SemanticChunk.source_hash == job.source_hash,
    )
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    chunks = db.scalars(query.order_by(SemanticChunk.chunk_index).offset(offset).limit(limit)).all()
    return SemanticChunksRead(
        document_id=document_id,
        status=state["status"],
        total=total,
        offset=offset,
        limit=limit,
        items=[SemanticChunkRead.model_validate(chunk) for chunk in chunks],
    )


@router.delete("/index/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document_index(document_id: str, db: Session = Depends(get_db)):
    _document_or_404(document_id, db)
    if is_index_active(document_id):
        raise HTTPException(status_code=409, detail="Wait for semantic indexing to finish before removing its index.")
    db.execute(delete(SemanticChunk).where(SemanticChunk.document_id == document_id))
    job = db.get(SemanticIndexJob, document_id)
    if job is not None:
        db.delete(job)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/search", response_model=SemanticSearchResponse)
def semantic_search(request: SemanticSearchRequest, db: Session = Depends(get_db)):
    threshold = settings.semantic_min_similarity if request.minimum_similarity is None else request.minimum_similarity
    selected_ids = request.document_ids
    if selected_ids is not None:
        found = set(db.scalars(select(Document.id).where(Document.id.in_(selected_ids))).all())
        if found != set(selected_ids):
            raise HTTPException(status_code=404, detail="One or more selected documents were not found")
        if not selected_ids:
            return SemanticSearchResponse(query=request.query, result_count=0, duration_ms=0, embedding_model=model_version(), minimum_similarity=threshold, results=[])

    try:
        ranked, duration_ms = retrieve_chunks(
            request.query,
            db,
            document_ids=selected_ids,
            top_k=request.top_k,
            minimum_similarity=threshold,
            embedder=embed_texts,
        )
    except EmbeddingModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    results = [SemanticSearchResult(
        document_id=chunk.document_id,
        document_title=title,
        chunk_id=chunk.chunk_id,
        chunk_index=chunk.chunk_index,
        retrieved_text=chunk.chunk_text,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        similarity_score=round(score, 6),
    ) for score, chunk, title in ranked]
    return SemanticSearchResponse(
        query=request.query,
        result_count=len(results),
        duration_ms=round(duration_ms, 2),
        embedding_model=model_version(),
        minimum_similarity=threshold,
        results=results,
    )
