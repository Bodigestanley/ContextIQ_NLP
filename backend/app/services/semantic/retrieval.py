from __future__ import annotations

import logging
import inspect
import time
from collections import OrderedDict
from collections.abc import Iterable
from threading import Lock

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.semantic import SemanticChunk, SemanticIndexJob
from app.services.semantic.embeddings import embed_texts, model_is_loaded, model_version, vector_from_blob

logger = logging.getLogger("contextiq.semantic")
_VECTOR_CACHE: OrderedDict[tuple[str, str, str, int], np.ndarray] = OrderedDict()
_VECTOR_CACHE_LIMIT = 4096
_VECTOR_CACHE_LOCK = Lock()


def rank_chunks(
    query_vector: np.ndarray,
    chunks: Iterable[tuple[SemanticChunk, str]],
    *,
    top_k: int,
    minimum_similarity: float,
    ensure_document_coverage: bool = False,
    selected_document_ids: list[str] | None = None,
    timings: dict[str, float] | None = None,
) -> list[tuple[float, SemanticChunk, str]]:
    """Rank compatible normalized float vectors using cosine similarity."""
    ranked: list[tuple[float, SemanticChunk, str]] = []
    vector_started = time.perf_counter()
    hits = 0
    for chunk, title in chunks:
        try:
            key = (chunk.chunk_id, chunk.source_hash, chunk.embedding_model, chunk.embedding_dimension)
            with _VECTOR_CACHE_LOCK:
                vector = _VECTOR_CACHE.get(key)
                if vector is not None:
                    hits += 1
                    _VECTOR_CACHE.move_to_end(key)
            if vector is None:
                vector = vector_from_blob(chunk.embedding, chunk.embedding_dimension)
                vector.setflags(write=False)
                with _VECTOR_CACHE_LOCK:
                    cached_vector = _VECTOR_CACHE.get(key)
                    if cached_vector is None:
                        _VECTOR_CACHE[key] = vector
                        if len(_VECTOR_CACHE) > _VECTOR_CACHE_LIMIT:
                            _VECTOR_CACHE.popitem(last=False)
                    else:
                        vector = cached_vector
                        hits += 1
                        _VECTOR_CACHE.move_to_end(key)
        except ValueError:
            logger.warning("Skipping invalid stored semantic vector for chunk %s", chunk.chunk_id)
            continue
        if len(vector) != len(query_vector):
            logger.warning("Skipping incompatible semantic vector for chunk %s", chunk.chunk_id)
            continue
        score = float(np.dot(query_vector, vector))
        if np.isfinite(score) and score >= minimum_similarity:
            ranked.append((score, chunk, title))
    if timings is not None:
        timings["stored_vector_rank_ms"] = round((time.perf_counter() - vector_started) * 1000, 2)
        timings["stored_vector_cache_hits"] = float(hits)
    ranked.sort(key=lambda item: (-item[0], item[1].document_id, item[1].chunk_index))
    if ensure_document_coverage and selected_document_ids and len(selected_document_ids) <= top_k:
        best_by_document: dict[str, tuple[float, SemanticChunk, str]] = {}
        for item in ranked:
            best_by_document.setdefault(item[1].document_id, item)
        covered = [best_by_document[identifier] for identifier in selected_document_ids if identifier in best_by_document]
        covered_ids = {item[1].chunk_id for item in covered}
        remainder = [item for item in ranked if item[1].chunk_id not in covered_ids]
        return (covered + remainder)[:top_k]
    return ranked[:top_k]


def retrieve_chunks(
    query: str,
    db: Session,
    *,
    document_ids: list[str] | None,
    top_k: int,
    minimum_similarity: float,
    embedder=None,
    ensure_document_coverage: bool = False,
    timings: dict[str, float] | None = None,
) -> tuple[list[tuple[float, SemanticChunk, str]], float]:
    """Shared Stage 5 retrieval path used by semantic search and Stage 6 RAG."""
    started = time.perf_counter()
    warm_before = model_is_loaded()
    embedding_started = time.perf_counter()
    embed_fn = embedder or embed_texts
    embedding_details: dict[str, float] = {}
    try:
        embed_parameters = inspect.signature(embed_fn).parameters
        accepts_timings = "timings" in embed_parameters or any(item.kind == inspect.Parameter.VAR_KEYWORD for item in embed_parameters.values())
    except (TypeError, ValueError):
        accepts_timings = False
    if accepts_timings:
        vectors, _ = embed_fn([query], allow_download=False, timings=embedding_details)
    else:
        vectors, _ = embed_fn([query], allow_download=False)
    embedding_ms = (time.perf_counter() - embedding_started) * 1000
    query_vector = vectors[0]
    db_started = time.perf_counter()
    stmt = (
        select(SemanticChunk, Document.title)
        .join(Document, Document.id == SemanticChunk.document_id)
        .join(SemanticIndexJob, SemanticIndexJob.document_id == SemanticChunk.document_id)
        .where(
            SemanticIndexJob.status == "indexed",
            SemanticIndexJob.embedding_model == model_version(),
            SemanticIndexJob.source_hash == SemanticChunk.source_hash,
            SemanticChunk.embedding_model == model_version(),
            SemanticChunk.embedding_status == "indexed",
        )
    )
    if document_ids is not None:
        stmt = stmt.where(SemanticChunk.document_id.in_(document_ids))
    chunks = db.execute(stmt).all()
    db_ms = (time.perf_counter() - db_started) * 1000
    rank_timings: dict[str, float] = {}
    ranked = rank_chunks(
        query_vector,
        chunks,
        top_k=top_k,
        minimum_similarity=minimum_similarity,
        ensure_document_coverage=ensure_document_coverage,
        selected_document_ids=document_ids,
        timings=rank_timings,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    if timings is not None:
        timings.update({
            "query_embedding_ms": round(embedding_ms, 2),
            "embedding_model_warm_before": float(warm_before),
            **embedding_details,
            "database_chunk_fetch_ms": round(db_ms, 2),
            **rank_timings,
            "candidate_chunk_count": float(len(chunks)),
        })
    return ranked, elapsed_ms
