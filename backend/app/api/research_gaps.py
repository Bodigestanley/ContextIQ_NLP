from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.session import SessionLocal, get_db
from app.models.document import Document
from app.models.nlp_analysis import NLPAnalysis
from app.models.semantic import SemanticIndexJob
from app.models.research_gap import ResearchGapRun
from app.schemas.research_gaps import ResearchGapAnalyzeRequest
from app.services.comparison import document_readiness, list_candidates
from app.services.research_gaps import ResearchGapInputError, _gap_fingerprint, _inputs, active_runs, fingerprints_are_current, reserve_run, run_research_gap_analysis, serialize_run

router = APIRouter(prefix="/api/research-gaps", tags=["evidence-based research-gap candidates"])


@router.get("/candidates")
def research_gap_candidates(db: Session = Depends(get_db)):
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
    return {"items": items, "max_documents": settings.research_gap_max_documents, "max_candidates": settings.research_gap_max_candidates}


@router.post("/analyze", status_code=202)
def create_research_gap_run(request: ResearchGapAnalyzeRequest, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    if request.include_llm_refinement:
        raise HTTPException(status_code=422, detail="Optional local LLM refinement is not enabled. Deterministic evidence extraction is available without Ollama.")
    if active_runs():
        raise HTTPException(status_code=409, detail="Another research-gap discovery is already running. Wait for it to finish before starting another run.")
    if request.document_ids is None:
        selected_ids = [item["document_id"] for item in list_candidates(db) if item["eligible"]]
    else:
        selected_ids = request.document_ids
    if not selected_ids:
        raise HTTPException(status_code=409, detail="No eligible research papers are available for research-gap discovery.")
    limit = min(settings.research_gap_max_documents, settings.knowledge_max_documents)
    if len(selected_ids) > limit:
        raise HTTPException(status_code=422, detail=f"Select no more than {limit} papers for one discovery run.")
    if request.minimum_evidence > max(1, len(selected_ids)):
        raise HTTPException(status_code=422, detail="minimum_evidence cannot exceed the selected paper count.")
    if request.categories == []:
        raise HTTPException(status_code=422, detail="Select at least one candidate category or leave categories unset to include all categories.")
    maximum_candidates = min(request.maximum_candidates, settings.research_gap_max_candidates)

    docs = db.scalars(select(Document).where(Document.id.in_(selected_ids))).all()
    by_id = {doc.id: doc for doc in docs}
    if set(by_id) != set(selected_ids):
        raise HTTPException(status_code=404, detail="One or more selected papers were not found.")
    fingerprints = {}
    for identifier in selected_ids:
        eligible, reason, analysis, index = document_readiness(db, by_id[identifier])
        if not eligible or analysis is None or index is None:
            raise HTTPException(status_code=409, detail=f"{by_id[identifier].title}: {reason or 'A completed NLP analysis and current semantic index are required.'}")
        fingerprints[identifier] = _gap_fingerprint(by_id[identifier], analysis, index)

    run_id = str(uuid4())
    if not reserve_run(run_id):
        raise HTTPException(status_code=409, detail="Another research-gap discovery is already running. Retry after it completes.")
    options = {
        "categories": request.categories,
        "maximum_candidates": maximum_candidates,
        "minimum_evidence": request.minimum_evidence,
        "include_llm_refinement": False,
    }
    run = ResearchGapRun(id=run_id, document_ids=selected_ids, source_fingerprints=fingerprints, options=options, status="queued")
    try:
        db.add(run)
        db.commit()
        background_tasks.add_task(run_research_gap_analysis, run_id, SessionLocal)
    except Exception:
        db.rollback()
        from app.services.research_gaps import release_run
        release_run(run_id)
        raise
    return serialize_run(run, include_result=False)


@router.get("/runs")
def list_research_gap_runs(db: Session = Depends(get_db)):
    rows = db.execute(select(
        ResearchGapRun.id, ResearchGapRun.status, ResearchGapRun.document_ids, ResearchGapRun.source_fingerprints, ResearchGapRun.options,
        ResearchGapRun.error_message, ResearchGapRun.created_at, ResearchGapRun.started_at, ResearchGapRun.completed_at,
        ResearchGapRun.result.is_not(None).label("has_result"),
        func.json_extract(ResearchGapRun.result, "$.candidate_count").label("candidate_count"),
    ).order_by(ResearchGapRun.created_at.desc()).limit(50)).mappings().all()
    freshness = {}
    items = []
    for run in rows:
        key = tuple(sorted(run["document_ids"] or []))
        if run["has_result"] and key not in freshness:
            try: freshness[key] = _inputs(db, list(key))[3]
            except (ResearchGapInputError, TypeError, ValueError): freshness[key] = None
        current = freshness.get(key)
        summary = {"candidate_count": run["candidate_count"]} if run["candidate_count"] is not None else {}
        item = {"run_id": run["id"], "status": run["status"], "document_ids": run["document_ids"], "papers_analyzed": len(run["document_ids"] or []), "options": run["options"], "created_at": run["created_at"].isoformat(), "started_at": run["started_at"].isoformat() if run["started_at"] else None, "completed_at": run["completed_at"].isoformat() if run["completed_at"] else None, "error_message": run["error_message"], "is_stale": bool(run["has_result"] and current is not None and current != run["source_fingerprints"])}
        if run["has_result"]: item["summary"] = summary
        items.append(item)
    return {"items": items}


@router.get("/runs/{run_id}")
def get_research_gap_run(run_id: str, db: Session = Depends(get_db)):
    run = db.get(ResearchGapRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Research-gap discovery run was not found.")
    return serialize_run(run, include_result=True, is_stale=not fingerprints_are_current(db, run) if run.result else False)
