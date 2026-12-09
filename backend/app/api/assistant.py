from __future__ import annotations

import json
import threading
import logging
import re
from time import perf_counter

from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.session import get_db
from app.models.document import Document, utc_now
from app.models.assistant_chat import AssistantConversation, AssistantMessage
from app.models.semantic import SemanticIndexJob
from app.schemas.assistant import AssistantChatRequest, AssistantChatResponse, AssistantModels, AssistantScope, AssistantStatus
from app.services.ollama import OllamaGenerationFailed, OllamaInvalidResponse, OllamaModelMissing, OllamaTimeout, OllamaUnavailable, list_models, ollama_status
from app.services.assistant_retrieval import classify_response_strategy, detect_question_intent, remove_resolved_titles, retrieve_assistant_chunks
from app.services.assistant_scope import EffectiveScope, ScopeResolutionError, resolve_effective_scope
from app.services.rag import UnsupportedModelClaim, build_context, extractive_fallback, generate_grounded_answer, multi_paper_evidence_fallback
from app.services.semantic.embeddings import EmbeddingModelUnavailable, model_is_cached, model_version
from app.services.semantic.indexing import source_hash
from app.models.semantic import SemanticIndexJob

router = APIRouter(prefix="/api/assistant", tags=["research assistant"])
_GENERATION_LOCK = threading.Lock()
logger = logging.getLogger("contextiq.assistant")
_MULTI_PAPER = re.compile(r"\b(?:compare|comparison|differ|difference|between|across|both papers|each paper)\b", re.I)


def _scope_read(scope: EffectiveScope) -> AssistantScope:
    mode = scope.mode if scope.document_ids else "empty"
    return AssistantScope(mode=mode, document_ids=list(scope.document_ids), document_titles=list(scope.document_titles))


def _current_indexed_ids(db: Session, documents: list[Document]) -> set[str]:
    rows = db.execute(
        select(Document.id, Document.extracted_text, SemanticIndexJob.source_hash)
        .join(SemanticIndexJob, SemanticIndexJob.document_id == Document.id)
        .where(SemanticIndexJob.status == "indexed", SemanticIndexJob.embedding_model == model_version())
    ).all()
    return {identifier for identifier, text, stored_hash in rows if text and source_hash(text) == stored_hash}


def _model_failure(status_code: int, category: str, message: str, scope: AssistantScope, evidence: list, total_ms: float):
    logger.warning("Assistant infrastructure failure category=%s", category)
    return JSONResponse(status_code=status_code, content={
        "detail": {"code": category, "message": message},
        "answer_type": "model_failure",
        "effective_scope": scope.model_dump(),
        "evidence_previews": [item.model_dump() for item in evidence],
        "total_time_ms": round(total_ms, 2),
    })


def _indexed_document_count(db: Session) -> int:
    rows = db.execute(
        select(Document.id, Document.extracted_text, SemanticIndexJob.source_hash)
        .join(SemanticIndexJob, SemanticIndexJob.document_id == Document.id)
        .where(
            SemanticIndexJob.status == "indexed",
            SemanticIndexJob.embedding_model == model_version(),
        )
    ).all()
    return sum(1 for _, text, stored_hash in rows if text and source_hash(text) == stored_hash)


def get_status(db: Session) -> AssistantStatus:
    local_status = ollama_status()
    installed = local_status["models"]
    model_available = settings.ollama_model in installed
    cached = model_is_cached()
    indexed_count = _indexed_document_count(db)
    semantic_available = cached and indexed_count > 0
    rag_available = bool(local_status["available"] and model_available and semantic_available)
    if not local_status["available"]:
        message = local_status["message"]
    elif not model_available:
        message = local_status["message"]
    elif not cached:
        message = "The sentence embedding model is not cached; index a paper while online before searching."
    elif indexed_count == 0:
        message = "Index a document with extracted text to enable research-grounded answers."
    else:
        message = "Local Ollama and semantic retrieval are ready. Answers are checked for valid source links."
    return AssistantStatus(
        ollama_available=local_status["available"],
        ollama_state=local_status.get("state", "connected" if local_status["available"] else "offline"),
        configured_model=settings.ollama_model,
        model_available=model_available,
        installed_models=installed,
        semantic_model_cached=cached,
        indexed_document_count=indexed_count,
        semantic_retrieval_available=semantic_available,
        rag_available=rag_available,
        message=message,
    )


@router.get("/status", response_model=AssistantStatus)
def assistant_status(db: Session = Depends(get_db)):
    return get_status(db)


@router.get("/models", response_model=AssistantModels)
def assistant_models():
    try:
        models = list_models()
    except OllamaUnavailable as exc:
        return AssistantModels(configured_model=settings.ollama_model, available=False, models=[], message=str(exc))
    except OllamaInvalidResponse as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    found = settings.ollama_model in models
    return AssistantModels(
        configured_model=settings.ollama_model,
        available=True,
        models=models,
        message="Configured model is installed." if found else "Configured model is not installed. Follow the local setup instructions to pull it.",
    )


@router.get("/health")
def assistant_health(db: Session = Depends(get_db)):
    result = get_status(db)
    if not result.ollama_available:
        raise HTTPException(status_code=503, detail=result.message)
    return {"status": "available" if result.rag_available else "degraded", "message": result.message}


@router.post("/chat", response_model=AssistantChatResponse)
def chat(request: AssistantChatRequest, db: Session = Depends(get_db)):
    conversation = db.get(AssistantConversation, request.conversation_id) if request.conversation_id else None
    if request.conversation_id and conversation is None:
        raise HTTPException(status_code=404, detail="Conversation was not found")
    client_id = request.client_message_id
    if client_id:
        prior = db.scalar(select(AssistantMessage).where(AssistantMessage.client_message_id == client_id))
        if prior:
            if prior.response_data and prior.response_data.get("http_status"):
                return JSONResponse(status_code=prior.response_data["http_status"], content=prior.response_data.get("body", {}))
            if prior.status == "completed" and prior.response_data:
                return AssistantChatResponse.model_validate(prior.response_data)
            raise HTTPException(status_code=409, detail="This message is already being processed or ended in failure. Start a new request to retry.")
    if conversation is None:
        conversation = AssistantConversation(id=str(uuid4()), title=request.question[:72].strip() or "New chat")
        db.add(conversation); db.flush()
    if conversation.title == "New chat":
        conversation.title = request.question[:72].strip() or "New chat"
    user_row = AssistantMessage(id=str(uuid4()), conversation_id=conversation.id, client_message_id=client_id, role="user", content=request.question, status="processing", effective_scope={"document_ids": request.document_ids or [], "selection_mode": "all_indexed" if request.document_ids is None else "selected"})
    db.add(user_row); conversation.updated_at = utc_now(); db.commit()
    try:
        response = _chat_impl(request, db)
        if isinstance(response, JSONResponse):
            response_data = {"http_status": response.status_code, "body": json.loads(response.body.decode("utf-8"))}
            user_row.status = "failed"; user_row.outcome = "failure"; user_row.response_data = response_data
            db.add(AssistantMessage(id=str(uuid4()), conversation_id=conversation.id, role="assistant", content="The assistant request did not complete successfully.", status="failed", response_data=response_data, outcome="failure"))
            conversation.updated_at = utc_now(); db.commit()
            return response
        response_data = response.model_dump(mode="json")
        user_row.status = "completed"; user_row.response_data = response_data; user_row.outcome = response.answer_type
        db.add(AssistantMessage(id=str(uuid4()), conversation_id=conversation.id, role="assistant", content=response.answer, status="completed", response_data=response_data, effective_scope=response.effective_scope.model_dump(mode="json"), outcome=response.answer_type))
        conversation.updated_at = utc_now(); db.commit()
        return response
    except HTTPException as exc:
        user_row.status = "failed"
        failure_text = exc.detail.get("message", "Assistant request failed") if isinstance(exc.detail, dict) else str(exc.detail)
        error_body = {"detail": exc.detail}
        user_row.response_data = {"http_status": exc.status_code, "body": error_body}; user_row.outcome = "failure"
        db.add(AssistantMessage(id=str(uuid4()), conversation_id=conversation.id, role="assistant", content=failure_text, status="failed", response_data={"failure_category": exc.detail.get("code") if isinstance(exc.detail, dict) else "request_failed"}, outcome="failure"))
        conversation.updated_at = utc_now(); db.commit()
        raise
    except Exception as exc:
        logger.exception("Assistant conversation request failed category=%s", type(exc).__name__)
        db.rollback()
        user_row = db.get(AssistantMessage, user_row.id)
        conversation = db.get(AssistantConversation, conversation.id)
        if user_row and conversation:
            user_row.status = "failed"
            db.add(AssistantMessage(id=str(uuid4()), conversation_id=conversation.id, role="assistant", content="The local assistant request failed. Check backend logs for the technical cause.", status="failed", response_data={"failure_category": "internal_failure"}, outcome="failure"))
            conversation.updated_at = utc_now(); db.commit()
        raise HTTPException(status_code=500, detail="The assistant request failed. No answer was accepted.") from exc


@router.get("/conversations")
def list_conversations(q: str = Query(default="", max_length=160), offset: int = Query(default=0, ge=0), limit: int = Query(default=30, ge=1, le=100), db: Session = Depends(get_db)):
    query = select(AssistantConversation).order_by(AssistantConversation.updated_at.desc(), AssistantConversation.id)
    if q.strip(): query = query.where(AssistantConversation.title.ilike(f"%{q.strip()}%"))
    rows = db.scalars(query.offset(offset).limit(limit + 1)).all()
    ids = [row.id for row in rows[:limit]]
    counts = dict(db.execute(select(AssistantMessage.conversation_id, func.count()).where(AssistantMessage.conversation_id.in_(ids)).group_by(AssistantMessage.conversation_id)).all()) if ids else {}
    values = []
    for row in rows[:limit]:
        values.append({"conversation_id": row.id, "title": row.title, "created_at": row.created_at.isoformat(), "updated_at": row.updated_at.isoformat(), "message_count": counts.get(row.id, 0)})
    return {"items": values, "offset": offset, "limit": limit, "has_more": len(rows) > limit}


@router.post("/conversations", status_code=201)
def create_conversation(db: Session = Depends(get_db)):
    row = AssistantConversation(id=str(uuid4()), title="New chat")
    db.add(row); db.commit(); db.refresh(row)
    return {"conversation_id": row.id, "title": row.title, "created_at": row.created_at.isoformat(), "updated_at": row.updated_at.isoformat()}


@router.get("/conversations/{conversation_id}/messages")
def conversation_messages(conversation_id: str, offset: int = Query(default=0, ge=0), limit: int = Query(default=50, ge=1, le=100), db: Session = Depends(get_db)):
    if db.get(AssistantConversation, conversation_id) is None: raise HTTPException(status_code=404, detail="Conversation was not found")
    rows = db.scalars(select(AssistantMessage).where(AssistantMessage.conversation_id == conversation_id).order_by(AssistantMessage.created_at, AssistantMessage.id).offset(offset).limit(limit + 1)).all()
    values = [{"message_id": row.id, "client_message_id": row.client_message_id, "role": row.role, "text": row.content, "status": row.status, "outcome": row.outcome, "response": row.response_data, "effective_scope": row.effective_scope, "created_at": row.created_at.isoformat()} for row in rows[:limit]]
    return {"items": values, "offset": offset, "limit": limit, "has_more": len(rows) > limit}


@router.patch("/conversations/{conversation_id}")
def rename_conversation(conversation_id: str, payload: dict, db: Session = Depends(get_db)):
    title = str(payload.get("title", "")).strip()
    if not title or len(title) > 160: raise HTTPException(status_code=422, detail="Title must contain 1 to 160 characters")
    row = db.get(AssistantConversation, conversation_id)
    if row is None: raise HTTPException(status_code=404, detail="Conversation was not found")
    row.title = title; row.updated_at = utc_now(); db.commit()
    return {"conversation_id": row.id, "title": row.title, "updated_at": row.updated_at.isoformat()}


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str, db: Session = Depends(get_db)):
    row = db.get(AssistantConversation, conversation_id)
    if row is None: raise HTTPException(status_code=404, detail="Conversation was not found")
    db.execute(delete(AssistantMessage).where(AssistantMessage.conversation_id == conversation_id))
    db.delete(row); db.commit()


def _chat_impl(request: AssistantChatRequest, db: Session):
    total_started = perf_counter()
    if request.document_ids is not None:
        found = set(db.scalars(select(Document.id).where(Document.id.in_(request.document_ids))).all())
        if found != set(request.document_ids):
            raise HTTPException(status_code=404, detail="One or more selected documents were not found")
        if not request.document_ids:
            return _insufficient(settings.ollama_model, 0.0, AssistantScope(mode="empty"), round((perf_counter() - total_started) * 1000, 2), response_strategy="no_selected_evidence")

    document_query_started = perf_counter()
    documents = db.scalars(select(Document).order_by(Document.id)).all()
    document_metadata_query_ms = (perf_counter() - document_query_started) * 1000
    scope_started = perf_counter()
    try:
        resolved_scope = resolve_effective_scope(request.question, documents, request.document_ids)
    except ScopeResolutionError as exc:
        raise HTTPException(status_code=409, detail={"code": exc.code, "message": str(exc)}) from exc
    scope_resolution_ms = (perf_counter() - scope_started) * 1000
    index_query_started = perf_counter()
    indexed_ids = _current_indexed_ids(db, documents)
    index_status_query_ms = (perf_counter() - index_query_started) * 1000
    missing_index = [identifier for identifier in resolved_scope.document_ids if identifier not in indexed_ids]
    if missing_index and resolved_scope.explicitly_named:
        title = next((doc.title for doc in documents if doc.id == missing_index[0]), "The named paper")
        raise HTTPException(status_code=409, detail={"code": "named_paper_not_indexed", "message": f"{title} is not currently indexed for Assistant retrieval. Index the paper first."})
    scoped_ids = [identifier for identifier in resolved_scope.document_ids if identifier in indexed_ids]
    titles_by_id = {doc.id: doc.title for doc in documents}
    resolved_scope = EffectiveScope(
        mode=resolved_scope.mode,
        document_ids=tuple(scoped_ids),
        document_titles=tuple(titles_by_id[identifier] for identifier in scoped_ids),
        explicitly_named=resolved_scope.explicitly_named,
    )
    scope_read = _scope_read(resolved_scope)
    if not scoped_ids:
        return _insufficient(settings.ollama_model, 0.0, scope_read, round((perf_counter() - total_started) * 1000, 2), response_strategy="no_indexed_evidence")

    multi_paper_question = len(scoped_ids) > 1 and bool(_MULTI_PAPER.search(request.question))
    intent = detect_question_intent(request.question, multiple_papers=multi_paper_question)
    response_strategy = classify_response_strategy(request.question, multiple_papers=multi_paper_question, intent=intent)
    retrieval_question = (
        remove_resolved_titles(request.question, list(resolved_scope.document_titles))
        if multi_paper_question and len(scoped_ids) > 1
        else request.question
    )
    retrieval_started = perf_counter()
    retrieval_metrics: dict[str, float] = {}
    try:
        ranked, retrieval_ms, retrieval_metrics = retrieve_assistant_chunks(
            retrieval_question,
            db,
            document_ids=scoped_ids,
            top_k=request.top_k,
            minimum_similarity=settings.semantic_min_similarity if request.minimum_similarity is None else request.minimum_similarity,
            intent=intent,
            require_document_coverage=multi_paper_question and len(scoped_ids) <= request.top_k,
            stage_metrics=retrieval_metrics,
        )
    except EmbeddingModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    retrieval_ms = max(retrieval_ms, (perf_counter() - retrieval_started) * 1000)
    context_started = perf_counter()
    context, retrieved_citations = build_context(ranked, max_chars=settings.rag_assistant_context_chars)
    context_ms = (perf_counter() - context_started) * 1000
    retrieval_metrics["document_metadata_query_ms"] = round(document_metadata_query_ms, 2)
    retrieval_metrics["scope_resolution_ms"] = round(scope_resolution_ms, 2)
    retrieval_metrics["index_freshness_lookup_ms"] = round(index_status_query_ms, 2)
    retrieval_metrics["context_construction_ms"] = round(context_ms, 2)
    logger.info("Assistant retrieval completed: passages=%d papers=%d context_chars=%d elapsed_ms=%.2f", len(retrieved_citations), len({item.document_id for item in retrieved_citations}), len(context), retrieval_ms)
    if not retrieved_citations:
        return _insufficient(settings.ollama_model, retrieval_ms, scope_read, round((perf_counter() - total_started) * 1000, 2), retrieval_metrics, context_ms, "insufficient_retrieval_evidence")

    # Prefer exact source extraction for directly answerable paper-objective
    # questions. The response is a verbatim sentence with the database passage
    # citation, so it avoids a costly model call and does not paraphrase evidence.
    fallback_answer, fallback_citations = ("", []) if multi_paper_question else extractive_fallback(request.question, retrieved_citations)
    if fallback_citations:
        return AssistantChatResponse(
            answer=fallback_answer, answer_type="extractive", effective_scope=scope_read,
            citations=fallback_citations, evidence_previews=[],
            retrieved_passage_count=len(retrieved_citations), model_name=settings.ollama_model,
            retrieval_time_ms=round(retrieval_ms, 2), context_construction_time_ms=round(context_ms, 2),
            generation_time_ms=0.0, validation_time_ms=0.0, response_strategy="exact_extractive_fallback",
            total_time_ms=round((perf_counter() - total_started) * 1000, 2),
            retrieval_metrics=retrieval_metrics, grounding_status="citation_links_validated",
            insufficient_evidence=False,
        )

    status_data = ollama_status()
    if not status_data["available"]:
        return _model_failure(503, "ollama_unavailable", status_data["message"], scope_read, retrieved_citations, (perf_counter() - total_started) * 1000)
    if settings.ollama_model not in status_data["models"]:
        return _model_failure(503, "model_missing", f"The configured Ollama model '{settings.ollama_model}' is not installed. Pull it locally, then retry.", scope_read, retrieved_citations, (perf_counter() - total_started) * 1000)
    if not _GENERATION_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="A local answer is already being generated. Wait for it to finish.")
    model_metrics: list[dict] = []
    timings: dict[str, float] = {}
    validation_started = perf_counter()
    answer_type = "generated"
    failure_category: str | None = None
    try:
        try:
            answer, cited, generation_ms = generate_grounded_answer(
                request.question, context, retrieved_citations,
                metrics_sink=model_metrics, timings=timings, strategy=response_strategy,
            )
            validation_ms = timings.get("validation_ms", max(0.0, (perf_counter() - validation_started) * 1000))
            if multi_paper_question and len(scoped_ids) > 1 and {item.document_id for item in cited} != set(scoped_ids):
                raise UnsupportedModelClaim("The answer did not cite evidence from every explicitly compared paper.")
        except OllamaModelMissing as exc:
            return _model_failure(503, "model_missing", str(exc), scope_read, retrieved_citations, (perf_counter() - total_started) * 1000)
        except OllamaTimeout as exc:
            return _model_failure(504, "model_timeout", "Local model generation timed out. Retrieved passages are available below; retry when the CPU is ready.", scope_read, retrieved_citations, (perf_counter() - total_started) * 1000)
        except OllamaGenerationFailed as exc:
            return _model_failure(502, "generation_failed", "The local model could not complete generation. Retrieved passages are available below; retry or check the local model service.", scope_read, retrieved_citations, (perf_counter() - total_started) * 1000)
        except OllamaUnavailable as exc:
            return _model_failure(503, "ollama_unavailable", str(exc), scope_read, retrieved_citations, (perf_counter() - total_started) * 1000)
        except OllamaInvalidResponse as exc:
            category = "unsupported_claim" if isinstance(exc, UnsupportedModelClaim) else "invalid_model_response"
            failure_category = category
            logger.warning("Assistant response rejected category=%s", category)
            if multi_paper_question:
                fallback_answer, fallback_citations = multi_paper_evidence_fallback(
                    request.question,
                    retrieved_citations,
                    list(zip(resolved_scope.document_ids, resolved_scope.document_titles)),
                )
            else:
                fallback_answer, fallback_citations = extractive_fallback(request.question, retrieved_citations)
            if fallback_citations:
                answer, cited, answer_type = fallback_answer, fallback_citations, "evidence_fallback" if multi_paper_question else "extractive"
                generation_ms = sum(float(item.get("wall_time_ms", 0)) for item in model_metrics)
                validation_ms = max(0.0, (perf_counter() - validation_started) * 1000)
            else:
                return AssistantChatResponse(
                    answer="The local model response did not pass the answer and source checks. No generated claim was accepted. Review the retrieved passages below or retry.",
                    answer_type="validation_failure", effective_scope=scope_read,
                    citations=[], evidence_previews=retrieved_citations,
                    retrieved_passage_count=len(retrieved_citations), model_name=settings.ollama_model,
                    retrieval_time_ms=round(retrieval_ms, 2), context_construction_time_ms=round(context_ms, 2),
                    generation_time_ms=round(sum(float(item.get("wall_time_ms", 0)) for item in model_metrics), 2),
                    validation_time_ms=round(max(0.0, (perf_counter() - validation_started) * 1000), 2),
                    total_time_ms=round((perf_counter() - total_started) * 1000, 2), response_strategy="rejected_model_output_no_fallback",
                    model_metrics=model_metrics, retrieval_metrics=retrieval_metrics, grounding_status="insufficient_evidence",
                    insufficient_evidence=True, failure_category=category,
                )
    finally:
        _GENERATION_LOCK.release()

    insufficient = not cited
    if insufficient:
        if multi_paper_question:
            fallback_answer, fallback_citations = multi_paper_evidence_fallback(
                request.question,
                retrieved_citations,
                list(zip(resolved_scope.document_ids, resolved_scope.document_titles)),
            )
        else:
            fallback_answer, fallback_citations = extractive_fallback(request.question, retrieved_citations)
        if fallback_citations:
            cited = fallback_citations
            insufficient = False
            answer_type = "evidence_fallback" if multi_paper_question else "extractive"
            answer = fallback_answer
    logger.info("Assistant response complete: outcome=%s claims_cited=%d evidence_previews=%d", "model_abstention" if insufficient else "citation_links_validated", len(cited), len(retrieved_citations) if insufficient else 0)
    return AssistantChatResponse(
        answer=answer,
        response_strategy=response_strategy if not insufficient else "model_abstention",
        answer_type="insufficient_evidence" if insufficient else answer_type,
        effective_scope=scope_read,
        citations=cited,
        evidence_previews=retrieved_citations if insufficient else [],
        retrieved_passage_count=len(retrieved_citations),
        model_name=settings.ollama_model,
        retrieval_time_ms=round(retrieval_ms, 2),
        context_construction_time_ms=round(context_ms, 2),
        generation_time_ms=round(generation_ms, 2),
        validation_time_ms=round(validation_ms, 2),
        total_time_ms=round((perf_counter() - total_started) * 1000, 2),
        model_metrics=model_metrics,
        retrieval_metrics=retrieval_metrics,
        failure_category=failure_category,
        grounding_status="insufficient_evidence" if insufficient else "citation_links_validated",
        insufficient_evidence=insufficient,
    )


def _insufficient(model_name: str, retrieval_ms: float, scope: AssistantScope, total_ms: float = 0.0, retrieval_metrics: dict | None = None, context_ms: float = 0.0, response_strategy: str = "insufficient_evidence") -> AssistantChatResponse:
    return AssistantChatResponse(
        answer="The indexed documents do not contain a passage that meets the retrieval threshold for this question.",
        response_strategy=response_strategy,
        answer_type="insufficient_evidence",
        effective_scope=scope,
        citations=[],
        evidence_previews=[],
        retrieved_passage_count=0,
        model_name=model_name,
        retrieval_time_ms=round(retrieval_ms, 2),
        context_construction_time_ms=round(context_ms, 2),
        generation_time_ms=0.0,
        validation_time_ms=0.0,
        total_time_ms=total_ms,
        retrieval_metrics=retrieval_metrics or {},
        grounding_status="insufficient_evidence",
        insufficient_evidence=True,
    )
