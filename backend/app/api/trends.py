import json
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.session import SessionLocal, get_db
from app.models.document import Document
from app.models.nlp_analysis import NLPAnalysis
from app.models.semantic import SemanticIndexJob
from app.models.trends import TrendRun
from app.schemas.trends import TrendAnalyzeRequest
from app.services.comparison import document_readiness, list_candidates
from app.services.trends import TrendInputError, _current_inputs, active_runs, fingerprints_are_current, _fingerprint, reserve_run, run_trend_analysis, serialize_run

router = APIRouter(prefix="/api/trends", tags=["topic and trend discovery"])


@router.get("/candidates")
def trend_candidates(db: Session = Depends(get_db)):
    items = list_candidates(db)
    for item in items:
        if not item["eligible"]:
            continue
        latest_v2 = db.scalar(select(NLPAnalysis).where(NLPAnalysis.document_id == item["document_id"], NLPAnalysis.processing_version == "nlp-v2", NLPAnalysis.status.in_(["completed", "completed_with_warnings"])).order_by(NLPAnalysis.processed_at.desc()))
        index = db.get(SemanticIndexJob, item["document_id"])
        if latest_v2 is None:
            item.update({"eligible": False, "reason": "A completed NLP v2 analysis is required"})
        elif index is None or index.status != "indexed":
            item.update({"eligible": False, "reason": "A current semantic index is required"})
    return {"items": items, "max_documents": settings.trend_max_documents}


@router.post("/analyze", status_code=202)
def create_trend_run(request: TrendAnalyzeRequest, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    if active_runs():
        raise HTTPException(status_code=409, detail="Another topic and trend analysis is already running. Wait for it to finish before starting another run.")
    if request.document_ids is None:
        candidates = list_candidates(db)
        selected_ids = [item["document_id"] for item in candidates if item["eligible"]]
    else:
        selected_ids = request.document_ids
    if not selected_ids:
        raise HTTPException(status_code=409, detail="No eligible research papers are available for topic and trend discovery.")
    if len(selected_ids) > min(settings.trend_max_documents, settings.knowledge_max_documents):
        raise HTTPException(status_code=422, detail=f"Select no more than {min(settings.trend_max_documents, settings.knowledge_max_documents)} papers for one analysis.")
    if request.topic_count is not None and request.topic_count > len(selected_ids):
        raise HTTPException(status_code=422, detail="topic_count cannot exceed the selected paper count.")
    if request.cluster_count is not None and request.cluster_count >= len(selected_ids):
        raise HTTPException(status_code=422, detail="cluster_count must be less than the selected paper count; clustering is not useful for singleton clusters.")

    docs = db.scalars(select(Document).where(Document.id.in_(selected_ids))).all()
    by_id = {doc.id: doc for doc in docs}
    if set(by_id) != set(selected_ids):
        raise HTTPException(status_code=404, detail="One or more selected papers were not found.")
    fingerprints = {}
    for identifier in selected_ids:
        eligible, reason, analysis, index = document_readiness(db, by_id[identifier])
        if not eligible or analysis is None or index is None:
            raise HTTPException(status_code=409, detail=f"{by_id[identifier].title}: {reason or 'A completed NLP analysis and current semantic index are required.'}")
        fingerprints[identifier] = _fingerprint(by_id[identifier], analysis, index)

    run_id = str(uuid4())
    if not reserve_run(run_id):
        raise HTTPException(status_code=409, detail="Another topic and trend analysis is already running. Retry after it completes.")
    run = TrendRun(
        id=run_id,
        document_ids=selected_ids,
        source_fingerprints=fingerprints,
        options={"topic_count": request.topic_count, "cluster_count": request.cluster_count, "top_term_count": request.top_term_count},
        status="queued",
    )
    try:
        db.add(run)
        db.commit()
        background_tasks.add_task(run_trend_analysis, run_id, SessionLocal)
    except Exception:
        db.rollback()
        from app.services.trends import release_run
        release_run(run_id)
        raise
    return serialize_run(run, include_result=False)


@router.get("/runs")
def list_trend_runs(db: Session = Depends(get_db)):
    rows = db.execute(select(
        TrendRun.id, TrendRun.status, TrendRun.document_ids, TrendRun.source_fingerprints, TrendRun.options,
        TrendRun.error_message, TrendRun.created_at, TrendRun.started_at, TrendRun.completed_at,
        TrendRun.result.is_not(None).label("has_result"),
        func.json_extract(TrendRun.result, "$.topic_count").label("topic_count"),
        func.json_extract(TrendRun.result, "$.cluster_count").label("cluster_count"),
        func.json_extract(TrendRun.result, "$.publication_years").label("publication_years"),
    ).order_by(TrendRun.created_at.desc()).limit(50)).mappings().all()
    freshness = {}
    items = []
    for run in rows:
        key = tuple(sorted(run["document_ids"] or []))
        if run["has_result"] and key not in freshness:
            try: freshness[key] = _current_inputs(db, list(key))[3]
            except (TrendInputError, TypeError, ValueError): freshness[key] = None
        current = freshness.get(key)
        summary = {name: run[name] for name in ("topic_count", "cluster_count") if run[name] is not None}
        if run["publication_years"] is not None:
            try:
                publication_years = json.loads(run["publication_years"]) if isinstance(run["publication_years"], str) else run["publication_years"]
            except (TypeError, ValueError):
                publication_years = None
            if isinstance(publication_years, dict):
                summary["publication_years"] = publication_years
        item = {"run_id": run["id"], "status": run["status"], "document_ids": run["document_ids"], "papers_analyzed": len(run["document_ids"] or []), "options": run["options"], "created_at": run["created_at"].isoformat(), "started_at": run["started_at"].isoformat() if run["started_at"] else None, "completed_at": run["completed_at"].isoformat() if run["completed_at"] else None, "error_message": run["error_message"], "is_stale": bool(run["has_result"] and current is not None and current != run["source_fingerprints"])}
        if run["has_result"]: item["summary"] = summary
        items.append(item)
    return {"items": items}


@router.get("/runs/{run_id}")
def get_trend_run(run_id: str, db: Session = Depends(get_db)):
    run = db.get(TrendRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Topic and trend analysis run was not found.")
    return serialize_run(run, include_result=True, is_stale=fingerprints_are_current(db, run) is False if run.result else False)
