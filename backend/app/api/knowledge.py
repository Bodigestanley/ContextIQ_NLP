from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.session import SessionLocal, get_db
from app.models.document import Document
from app.models.knowledge import KnowledgeRun
from app.schemas.knowledge import KnowledgeExtractRequest
from app.services.comparison import list_candidates
from app.services.knowledge import _current_inputs, _source_fingerprint, active_runs, fingerprints_are_current, knowledge_document_readiness, reserve_run, run_knowledge_extraction, serialize_run

router = APIRouter(prefix="/api/knowledge", tags=["cross-paper knowledge"])


@router.get("/candidates")
def knowledge_candidates(db: Session = Depends(get_db)):
    items = list_candidates(db)
    docs = {doc.id: doc for doc in db.scalars(select(Document)).all()}
    for item in items:
        if item["eligible"] and item["document_id"] in docs:
            ready, reason, _, _ = knowledge_document_readiness(db, docs[item["document_id"]])
            item["eligible"] = ready
            item["reason"] = reason
    return {"items": items, "max_documents": settings.knowledge_max_documents, "required_nlp_version": "nlp-v2"}


@router.post("/extract", status_code=202)
def extract_knowledge(request: KnowledgeExtractRequest, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    if active_runs():
        raise HTTPException(status_code=409, detail="Another knowledge extraction is already running. Wait for it to finish before starting a second run.")

    if request.document_ids is None:
        all_candidates = knowledge_candidates(db)
        selected_ids = [item["document_id"] for item in all_candidates["items"] if item["eligible"]]
    else:
        selected_ids = request.document_ids
    if not selected_ids:
        raise HTTPException(status_code=409, detail="No eligible research papers are available for knowledge extraction.")
    if len(selected_ids) > settings.knowledge_max_documents:
        raise HTTPException(status_code=422, detail=f"Select no more than {settings.knowledge_max_documents} papers for one knowledge run.")
    if request.minimum_document_frequency > len(selected_ids):
        raise HTTPException(status_code=422, detail="minimum_document_frequency cannot exceed the selected paper count.")

    docs = db.scalars(select(Document).where(Document.id.in_(selected_ids))).all()
    by_id = {doc.id: doc for doc in docs}
    if set(by_id) != set(selected_ids):
        raise HTTPException(status_code=404, detail="One or more selected papers were not found.")
    fingerprints = {}
    for identifier in selected_ids:
        eligible, reason, analysis, index = knowledge_document_readiness(db, by_id[identifier])
        if not eligible:
            raise HTTPException(status_code=409, detail=f"{by_id[identifier].title}: {reason}")
        fingerprints[identifier] = _source_fingerprint(by_id[identifier], analysis, index)

    run_id = str(uuid4())
    if not reserve_run(run_id):
        raise HTTPException(status_code=409, detail="Another knowledge extraction is already running. Retry after it completes.")
    run = KnowledgeRun(
        id=run_id,
        document_ids=selected_ids,
        source_fingerprints=fingerprints,
        options={
            "minimum_document_frequency": request.minimum_document_frequency,
            "maximum_concepts": request.maximum_concepts,
            "include_llm_findings": request.include_llm_findings,
        },
        status="queued",
    )
    try:
        db.add(run)
        db.commit()
        background_tasks.add_task(run_knowledge_extraction, run_id, SessionLocal)
    except Exception:
        db.rollback()
        from app.services.knowledge import _ACTIVE_LOCK, _ACTIVE_RUNS
        with _ACTIVE_LOCK:
            _ACTIVE_RUNS.discard(run_id)
        raise
    return serialize_run(run, include_result=False)


@router.get("/runs")
def list_knowledge_runs(db: Session = Depends(get_db)):
    rows = db.execute(select(
        KnowledgeRun.id, KnowledgeRun.status, KnowledgeRun.document_ids, KnowledgeRun.source_fingerprints, KnowledgeRun.options,
        KnowledgeRun.error_message, KnowledgeRun.created_at, KnowledgeRun.started_at, KnowledgeRun.completed_at,
        KnowledgeRun.result.is_not(None).label("has_result"),
        func.json_extract(KnowledgeRun.result, "$.concept_count").label("concept_count"),
        func.json_extract(KnowledgeRun.result, "$.shared_concept_count").label("shared_concept_count"),
        func.json_extract(KnowledgeRun.result, "$.unique_concept_count").label("unique_concept_count"),
        func.json_extract(KnowledgeRun.result, "$.entity_count").label("entity_count"),
    ).order_by(KnowledgeRun.created_at.desc()).limit(50)).mappings().all()
    freshness = {}
    items = []
    for run in rows:
        key = tuple(sorted(run["document_ids"] or []))
        if run["has_result"] and key not in freshness:
            try: freshness[key] = _current_inputs(db, list(key))[3]
            except (ValueError, TypeError): freshness[key] = None
        current = freshness.get(key)
        summary = {name: run[name] for name in ("concept_count", "shared_concept_count", "unique_concept_count", "entity_count") if run[name] is not None}
        item = {"run_id": run["id"], "status": run["status"], "document_ids": run["document_ids"], "papers_analyzed": len(run["document_ids"] or []), "options": run["options"], "created_at": run["created_at"].isoformat(), "started_at": run["started_at"].isoformat() if run["started_at"] else None, "completed_at": run["completed_at"].isoformat() if run["completed_at"] else None, "error_message": run["error_message"], "is_stale": bool(run["has_result"] and current is not None and current != run["source_fingerprints"])}
        if run["has_result"]: item["summary"] = summary
        items.append(item)
    return {"items": items}


@router.get("/runs/{run_id}")
def get_knowledge_run(run_id: str, db: Session = Depends(get_db)):
    run = db.get(KnowledgeRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Knowledge extraction run was not found.")
    return serialize_run(run, include_result=True, is_stale=not fingerprints_are_current(db, run) if run.result else False)


@router.get("/runs/{run_id}/graph")
def get_knowledge_graph(run_id: str, db: Session = Depends(get_db)):
    run = db.get(KnowledgeRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Knowledge extraction run was not found.")
    if not run.result:
        raise HTTPException(status_code=409, detail="The knowledge graph is unavailable until extraction completes.")
    return {"run_id": run_id, "is_stale": not fingerprints_are_current(db, run), **run.result.get("graph", {"nodes": [], "edges": []})}
