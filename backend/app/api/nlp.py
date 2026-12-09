import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.session import get_db
from app.models.document import Document, utc_now
from app.models.nlp_analysis import NLPAnalysis
from app.schemas.nlp import CorpusTfidfRequest, NLPAnalysisRead
from app.services.nlp.pipeline import PROCESSING_VERSION, analyze_text
from app.services.nlp.preprocessing import normalize_text
from app.services.nlp.stop_words import get_english_stop_words, remove_stop_words
from app.services.nlp.tfidf_analysis import corpus_tfidf
from app.services.nlp.tokenization import tokenize_text
from app.services.semantic.indexing import load_extracted_pages

logger = logging.getLogger("contextiq.nlp")
router = APIRouter(prefix="/api/nlp", tags=["nlp"])
MAX_CORPUS_TEXT_CHARS = 5_000_000
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _analysis_lock(document_id: str) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(document_id, threading.Lock())


def _get_document(document_id: str, db: Session) -> Document:
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


def _latest_analysis(document_id: str, db: Session) -> NLPAnalysis:
    analysis = db.scalars(
        select(NLPAnalysis)
        .where(NLPAnalysis.document_id == document_id)
        .order_by(NLPAnalysis.processed_at.desc(), NLPAnalysis.updated_at.desc(), NLPAnalysis.created_at.desc(), NLPAnalysis.id.asc())
    ).first()
    if analysis is None:
        raise HTTPException(status_code=404, detail="NLP analysis has not been run for this document")
    return analysis


@router.post(
    "/documents/{document_id}/analyze",
    response_model=NLPAnalysisRead,
    status_code=status.HTTP_200_OK,
)
def analyze_document(
    document_id: str,
    max_keywords: int = Query(default=30, ge=1, le=100),
    db: Session = Depends(get_db),
):
    lock = _analysis_lock(document_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="NLP analysis is already running for this document")
    try:
        document = _get_document(document_id, db)
        if not document.extracted_text or not document.extracted_text.strip():
            raise HTTPException(status_code=422, detail="This document has no selectable extracted text to analyze")
        if len(document.extracted_text) > settings.nlp_max_text_chars:
            raise HTTPException(
                status_code=413,
                detail=f"Document text exceeds the configured NLP limit of {settings.nlp_max_text_chars:,} characters",
            )

        analysis = db.scalars(
            select(NLPAnalysis).where(
                NLPAnalysis.document_id == document_id,
                NLPAnalysis.processing_version == PROCESSING_VERSION,
            )
        ).first()
        if analysis is not None and analysis.status == "processing":
            updated = analysis.updated_at
            if updated.tzinfo is None:
                updated = updated.replace(tzinfo=timezone.utc)
            if utc_now() - updated < timedelta(minutes=30):
                raise HTTPException(status_code=409, detail="NLP analysis is already running for this document")
        existing_analysis = analysis
        started = time.perf_counter()
        try:
            try:
                source_pages = load_extracted_pages(document)
            except Exception as exc:
                logger.warning("Could not load page map for NLP document %s (%s); using the stored text as page 1", document_id, type(exc).__name__)
                source_pages = [{"page_number": 1, "text": document.extracted_text}]
            result = analyze_text(
                document.extracted_text,
                max_keywords=max_keywords,
                pages=source_pages,
                document_metadata=document.metadata_dict,
                document_title=document.title,
                original_filename=document.original_filename,
                category=document.category,
            )
        except ValueError as exc:
            if existing_analysis is None:
                analysis = NLPAnalysis(
                    id=str(uuid4()), document_id=document_id, status="failed",
                    processing_version=PROCESSING_VERSION, error_message=str(exc)[:500],
                    processed_at=utc_now(), updated_at=utc_now(),
                )
                db.add(analysis)
                db.commit()
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("NLP processing failed for document %s", document_id)
            if existing_analysis is None:
                analysis = NLPAnalysis(
                    id=str(uuid4()), document_id=document_id, status="failed",
                    processing_version=PROCESSING_VERSION,
                    error_message="NLP processing failed; see server logs for details.",
                    processed_at=utc_now(), updated_at=utc_now(),
                )
                db.add(analysis)
                db.commit()
            raise HTTPException(status_code=500, detail="NLP processing failed. Please retry the analysis.") from exc

        if analysis is None:
            analysis = NLPAnalysis(
                id=str(uuid4()), document_id=document_id, status="processing",
                processing_version=PROCESSING_VERSION,
            )
            db.add(analysis)
        analysis.processed_text_preview = result["processed_text_preview"]
        result["statistics"]["duration_ms"] = round((time.perf_counter() - started) * 1000, 2)
        for field in (
            "statistics", "tokenization", "stop_words", "stemming", "lemmatization",
            "keywords", "entities", "tfidf", "abstract_analysis", "capabilities", "warnings",
            "extracted_metadata", "technical_concepts", "sections", "entity_review",
        ):
            result_field = "metadata" if field == "extracted_metadata" else field
            setattr(analysis, field, result.get(result_field, {} if field == "extracted_metadata" else []))
        analysis.status = "completed_with_warnings" if result["warnings"] else "completed"
        analysis.error_message = None
        analysis.processed_at = utc_now()
        analysis.updated_at = utc_now()
        try:
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            logger.exception("Could not persist NLP analysis for document %s", document_id)
            raise HTTPException(status_code=409, detail="An NLP analysis was saved concurrently; reload the document analysis") from exc
        db.refresh(analysis)
        return analysis
    finally:
        lock.release()


@router.get("/documents/{document_id}/analysis", response_model=NLPAnalysisRead)
def get_analysis(document_id: str, db: Session = Depends(get_db)):
    _get_document(document_id, db)
    return _latest_analysis(document_id, db)


@router.get("/documents/{document_id}/keywords")
def get_keywords(
    document_id: str,
    limit: int = Query(default=30, ge=1, le=100),
    db: Session = Depends(get_db),
):
    _get_document(document_id, db)
    analysis = _latest_analysis(document_id, db)
    return {"document_id": document_id, "analysis_id": analysis.id, "keywords": analysis.keywords[:limit]}


@router.get("/documents/{document_id}/entities")
def get_entities(
    document_id: str,
    label: str | None = Query(default=None, max_length=30),
    limit: int = Query(default=100, ge=1, le=300),
    db: Session = Depends(get_db),
):
    _get_document(document_id, db)
    analysis = _latest_analysis(document_id, db)
    entities = analysis.entities
    if label:
        entities = [item for item in entities if item["label"].casefold() == label.casefold()]
    return {"document_id": document_id, "analysis_id": analysis.id, "entities": entities[:limit]}


@router.get("/documents/{document_id}/statistics")
def get_statistics(document_id: str, db: Session = Depends(get_db)):
    _get_document(document_id, db)
    analysis = _latest_analysis(document_id, db)
    return {"document_id": document_id, "analysis_id": analysis.id, "statistics": analysis.statistics}


@router.get("/documents/{document_id}/abstract")
def get_abstract_analysis(document_id: str, db: Session = Depends(get_db)):
    _get_document(document_id, db)
    analysis = _latest_analysis(document_id, db)
    return {"document_id": document_id, "analysis_id": analysis.id, **analysis.abstract_analysis}


@router.post("/corpus/tfidf")
def get_corpus_tfidf(request: CorpusTfidfRequest, db: Session = Depends(get_db)):
    if len(set(request.document_ids)) != len(request.document_ids):
        raise HTTPException(status_code=422, detail="document_ids must not contain duplicates")
    documents = db.scalars(select(Document).where(Document.id.in_(request.document_ids))).all()
    by_id = {document.id: document for document in documents}
    missing = [document_id for document_id in request.document_ids if document_id not in by_id]
    if missing:
        raise HTTPException(status_code=404, detail="One or more selected documents were not found")
    if any(not by_id[document_id].extracted_text or not by_id[document_id].extracted_text.strip() for document_id in request.document_ids):
        raise HTTPException(status_code=422, detail="All selected documents must have selectable extracted text")
    corpus = []
    corpus_characters = 0
    for document_id in request.document_ids:
        document = by_id[document_id]
        if len(document.extracted_text) > settings.nlp_max_text_chars:
            raise HTTPException(status_code=413, detail="A selected document exceeds the configured NLP text limit")
        corpus_characters += len(document.extracted_text)
        if corpus_characters > MAX_CORPUS_TEXT_CHARS:
            raise HTTPException(status_code=413, detail="The selected corpus exceeds the 5,000,000 character TF-IDF limit")
        tokens = tokenize_text(normalize_text(document.extracted_text))["tokens"]
        stop_set, _, _ = get_english_stop_words()
        filtered, _ = remove_stop_words(tokens, stop_set)
        corpus.append({"document_id": document.id, "title": document.title, "tokens": filtered})
    return corpus_tfidf(corpus, max_terms=request.max_terms)
