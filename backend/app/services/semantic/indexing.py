from __future__ import annotations

import hashlib
import json
import logging
import threading
from datetime import datetime
from typing import Callable
from uuid import uuid4

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.document import Document, utc_now
from app.models.semantic import SemanticChunk, SemanticIndexJob
from app.services.pdf_service import safe_storage_path
from app.services.semantic.chunking import chunk_pages
from app.services.semantic.embeddings import embed_texts, model_version

logger = logging.getLogger("contextiq.semantic")
_ACTIVE_JOBS: set[str] = set()
_ACTIVE_LOCK = threading.Lock()


class SemanticIndexError(RuntimeError):
    pass


def is_index_active(document_id: str) -> bool:
    with _ACTIVE_LOCK:
        return document_id in _ACTIVE_JOBS


def source_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="strict")).hexdigest()


def load_extracted_pages(document: Document) -> list[dict]:
    path = safe_storage_path(document.extracted_text_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SemanticIndexError("Stored extracted page text is unavailable or invalid. Re-upload the PDF to restore it.") from exc
    pages = payload.get("pages") if isinstance(payload, dict) else None
    if not isinstance(pages, list):
        raise SemanticIndexError("Stored extracted page text is invalid. Re-upload the PDF to restore it.")
    return pages


def job_status(job: SemanticIndexJob | None, document_id: str) -> dict:
    if job is None:
        return {
            "document_id": document_id,
            "status": "not_indexed",
            "embedding_model": model_version(),
            "chunk_count": 0,
            "error_message": None,
            "created_at": None,
            "started_at": None,
            "completed_at": None,
        }
    data = {
        "document_id": job.document_id,
        "status": job.status,
        "embedding_model": job.embedding_model,
        "chunk_count": job.chunk_count,
        "error_message": job.error_message,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "completed_at": job.completed_at,
    }
    with _ACTIVE_LOCK:
        active = document_id in _ACTIVE_JOBS
    if job.status in {"pending", "indexing"} and not active:
        job.status = "failed"
        job.error_message = "Indexing stopped before completion. Retry indexing to continue."
        job.updated_at = utc_now()
        data.update(status=job.status, error_message=job.error_message)
    return data


def schedule_index(
    document: Document,
    db: Session,
    background_tasks,
    session_factory: Callable[[], Session],
    *,
    force: bool = False,
) -> tuple[dict, bool]:
    if document.processing_status != "completed" or not document.extracted_text or not document.extracted_text.strip():
        raise SemanticIndexError("This document has no successfully extracted selectable text to index.")
    digest = source_hash(document.extracted_text)
    job = db.get(SemanticIndexJob, document.id)
    if job and job.status == "indexed" and job.source_hash == digest and job.embedding_model == model_version() and not force:
        return job_status(job, document.id), False

    with _ACTIVE_LOCK:
        if document.id in _ACTIVE_JOBS:
            raise SemanticIndexError("Semantic indexing is already running for this document.")
        _ACTIVE_JOBS.add(document.id)
    try:
        now = utc_now()
        if job is None:
            job = SemanticIndexJob(
                document_id=document.id,
                status="pending",
                embedding_model=model_version(),
                source_hash=digest,
                chunk_count=0,
                created_at=now,
                updated_at=now,
            )
            db.add(job)
        else:
            job.status = "pending"
            job.embedding_model = model_version()
            job.source_hash = digest
            job.chunk_count = 0
            job.error_message = None
            job.started_at = None
            job.completed_at = None
            job.updated_at = now
        db.commit()
        background_tasks.add_task(run_index_job, document.id, session_factory)
        return job_status(job, document.id), True
    except Exception:
        db.rollback()
        with _ACTIVE_LOCK:
            _ACTIVE_JOBS.discard(document.id)
        raise


def run_index_job(document_id: str, session_factory: Callable[[], Session]) -> None:
    db = session_factory()
    try:
        document = db.get(Document, document_id)
        job = db.get(SemanticIndexJob, document_id)
        if document is None or job is None:
            return
        job.status = "indexing"
        job.started_at = utc_now()
        job.updated_at = job.started_at
        job.error_message = None
        db.commit()

        pages = load_extracted_pages(document)
        chunks = chunk_pages(pages)
        if not chunks:
            raise SemanticIndexError("No usable text chunks were found in the extracted document.")
        if source_hash(document.extracted_text or "") != job.source_hash:
            raise SemanticIndexError("The extracted document changed during indexing. Retry the index request.")

        vectors, dimension = embed_texts([chunk["chunk_text"] for chunk in chunks], allow_download=True)
        db.expire_all()
        document = db.get(Document, document_id)
        job = db.get(SemanticIndexJob, document_id)
        if document is None or job is None or job.status != "indexing":
            return
        db.execute(delete(SemanticChunk).where(SemanticChunk.document_id == document_id))
        for chunk, vector in zip(chunks, vectors, strict=True):
            db.add(SemanticChunk(
                chunk_id=str(uuid4()),
                document_id=document_id,
                chunk_index=chunk["chunk_index"],
                page_start=chunk["page_start"],
                page_end=chunk["page_end"],
                chunk_text=chunk["chunk_text"],
                token_count=chunk["token_count"],
                source_hash=job.source_hash,
                embedding_model=job.embedding_model,
                embedding_dimension=dimension,
                embedding=vector.astype("<f4", copy=False).tobytes(),
                embedding_status="indexed",
            ))
        job.status = "indexed"
        job.chunk_count = len(chunks)
        job.error_message = None
        job.completed_at = utc_now()
        job.updated_at = job.completed_at
        db.commit()
    except Exception as exc:
        db.rollback()
        job = db.get(SemanticIndexJob, document_id)
        if job is not None:
            job.status = "failed"
            job.chunk_count = 0
            job.error_message = str(exc)[:500] if isinstance(exc, SemanticIndexError) else (
                str(exc)[:500] if exc.__class__.__name__ == "EmbeddingModelUnavailable" else
                "Semantic indexing failed. Check the extracted text and local model, then retry."
            )
            job.completed_at = utc_now()
            job.updated_at = job.completed_at
            db.commit()
        logger.warning("Semantic indexing failed for document %s (%s)", document_id, type(exc).__name__)
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE_JOBS.discard(document_id)
        db.close()


def recover_interrupted_jobs(session: Session) -> None:
    jobs = session.scalars(select(SemanticIndexJob).where(SemanticIndexJob.status.in_(["pending", "indexing"]))).all()
    for job in jobs:
        job.status = "failed"
        job.error_message = "Indexing stopped before completion. Retry indexing to continue."
        job.completed_at = datetime.now(job.updated_at.tzinfo) if job.updated_at and job.updated_at.tzinfo else utc_now()
        job.updated_at = utc_now()
    if jobs:
        session.commit()
