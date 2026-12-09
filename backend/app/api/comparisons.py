from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.session import SessionLocal, get_db
from app.models.comparison import PaperComparison
from app.models.document import Document
from app.schemas.comparison import ComparisonCreate
from app.services.comparison import (
    COMPARISON_ALGORITHM_VERSION,
    COMPARISON_FINGERPRINT_SCHEMA,
    comparison_is_current,
    comparison_scope_fingerprint,
    comparison_source_fingerprint,
    document_readiness,
    list_candidates,
    run_comparison,
    serialize_comparison,
)

router = APIRouter(prefix="/api/comparisons", tags=["paper comparison"])


@router.get("/candidates")
def candidates(db: Session = Depends(get_db)):
    return {"items": list_candidates(db), "max_selection": 5}


@router.post("")
def create_comparison(request: ComparisonCreate, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    documents = db.scalars(select(Document).where(Document.id.in_(request.document_ids))).all()
    by_id = {doc.id: doc for doc in documents}
    if set(by_id) != set(request.document_ids):
        raise HTTPException(status_code=404, detail="One or more selected papers were not found")
    scope_hash = comparison_scope_fingerprint(request.document_ids, request.include_ai_synthesis)
    fingerprints = {
        "schema": COMPARISON_FINGERPRINT_SCHEMA,
        "scope_hash": scope_hash,
        "configuration": {
            "include_ai_synthesis": request.include_ai_synthesis,
            "algorithm_version": COMPARISON_ALGORITHM_VERSION,
        },
    }
    for identifier in request.document_ids:
        eligible, reason, analysis, index = document_readiness(db, by_id[identifier])
        if not eligible:
            raise HTTPException(status_code=409, detail=f"{by_id[identifier].title}: {reason}")
        fingerprints[identifier] = comparison_source_fingerprint(by_id[identifier], analysis, index)
    active = db.scalars(select(PaperComparison).where(PaperComparison.status.in_(["queued", "processing"]))).all()
    for existing in active:
        saved = existing.source_fingerprints or {}
        if existing.document_ids == request.document_ids and saved.get("scope_hash") == scope_hash:
            return serialize_comparison(existing)
    record = PaperComparison(id=str(uuid4()), document_ids=request.document_ids, source_fingerprints=fingerprints, status="queued")
    db.add(record)
    db.commit()
    background_tasks.add_task(run_comparison, record.id, SessionLocal)
    return serialize_comparison(record)


@router.get("")
def list_comparisons(db: Session = Depends(get_db)):
    records = db.scalars(select(PaperComparison).order_by(PaperComparison.created_at.desc()).limit(50)).all()
    return {"items": [serialize_comparison(record, is_stale=bool(record.result) and not comparison_is_current(db, record)) for record in records]}


@router.get("/{comparison_id}")
def get_comparison(comparison_id: str, db: Session = Depends(get_db)):
    record = db.get(PaperComparison, comparison_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Comparison was not found")
    return serialize_comparison(record, is_stale=bool(record.result) and not comparison_is_current(db, record))


@router.delete("/{comparison_id}", status_code=204)
def delete_comparison(comparison_id: str, db: Session = Depends(get_db)):
    record = db.get(PaperComparison, comparison_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Comparison was not found")
    if record.status in {"queued", "processing"}:
        raise HTTPException(status_code=409, detail="An active comparison cannot be deleted. Wait for it to finish, then remove the saved run.")
    db.delete(record)
    db.commit()
