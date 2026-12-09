from __future__ import annotations

import logging
import re
import time
from collections import OrderedDict
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from app.core.config import settings
from app.models.document import Document
from app.models.nlp_analysis import NLPAnalysis
from app.models.semantic import SemanticChunk
from app.services.nlp.pipeline import PROCESSING_VERSION
from app.services.assistant_scope import normalize_title
from app.services.semantic.retrieval import retrieve_chunks

logger = logging.getLogger("contextiq.assistant.retrieval")

_LEXICAL_CACHE: OrderedDict[tuple, tuple[TfidfVectorizer, Any]] = OrderedDict()
_LEXICAL_CACHE_LIMIT = 4
_INTENT_TERMS = {
    "objective": "abstract introduction research objective aim purpose contribution propose present architecture",
    "abstract": "abstract introduction summary contribution purpose propose present",
    "methodology": "method methodology approach architecture model design procedure implementation training",
    "results": "experimental results evaluation dataset benchmark measures performance findings",
    "limitations": "limitations discussion challenges weaknesses future work conclusion",
    "future_work": "future work directions limitations challenges conclusion",
    "authors": "authors author affiliation",
    "title": "paper title article title",
    "doi": "doi digital object identifier",
    "publication_year": "publication date year published",
    "keywords": "author keywords index terms",
    "comparison": "abstract contribution method approach results evidence",
    "general": "",
}
_PREFERRED_SECTIONS = {
    "objective": {"abstract", "introduction"},
    "abstract": {"abstract"},
    "methodology": {"method", "methodology", "methods", "model_architecture", "architecture", "experimental_setup"},
    "results": {"results", "experiments", "experimental_results", "evaluation"},
    "limitations": {"limitations", "discussion", "conclusion", "conclusions"},
    "future_work": {"future_work", "discussion", "conclusion", "conclusions"},
}
_REFERENCE_SECTIONS = {"references", "bibliography"}
_WORD = re.compile(r"[a-z0-9]+", re.I)
_TITLE_CONNECTORS = re.compile(r"\b(?:compare|comparison|between|across|both|each|paper|papers|with|and|the|using|about|of|in|for)\b", re.I)
_TITLE_QUERY_STOP = set(ENGLISH_STOP_WORDS) | {
    "analysis", "application", "applications", "challenge", "challenges", "current", "deep", "dive",
    "implementation", "landscape", "opportunity", "opportunities", "research", "review", "state",
    "survey", "technology", "trends", "dissecting", "need", "system", "systems",
}


def remove_resolved_titles(question: str, document_titles: list[str] | tuple[str, ...]) -> str:
    """Remove only fully matched paper-title token spans from the retrieval query."""
    tokens = list(re.finditer(r"[a-z0-9]+", question, flags=re.I))
    normalized = [normalize_title(match.group()) for match in tokens]
    spans: list[tuple[int, int]] = []
    topic_terms: list[str] = []
    for title in document_titles:
        title_tokens = normalize_title(title).split()
        if not title_tokens:
            continue
        width = len(title_tokens)
        for start in range(0, len(normalized) - width + 1):
            if normalized[start:start + width] == title_tokens:
                spans.append((tokens[start].start(), tokens[start + width - 1].end()))
                topic_terms.extend(token for token in title_tokens if len(token) >= 3 and token not in _TITLE_QUERY_STOP)
                break
    result = question
    for start, end in sorted(spans, reverse=True):
        result = result[:start] + " " + result[end:]
    result = _TITLE_CONNECTORS.sub(" ", result)
    result = re.sub(r"[^a-z0-9]+", " ", result, flags=re.I)
    result = re.sub(r"\s+", " ", result).strip()
    result = " ".join([result, *dict.fromkeys(topic_terms)]).strip()
    # Keep the original request if removing titles would leave no meaningful query.
    return result if len(_WORD.findall(result)) >= 2 else question


def detect_question_intent(question: str, *, multiple_papers: bool = False) -> str:
    q = question.casefold()
    if re.search(r"\b(?:abstract|summari[sz]e the abstract)\b", q):
        return "abstract"
    if re.search(r"\b(?:main )?(?:objective|aim|purpose|goal|contribution)\b", q):
        return "objective"
    if re.search(r"\b(?:authors?|authored|who wrote)\b", q):
        return "authors"
    if re.search(r"\b(?:paper|article|study) title\b|\bwhat is the title\b", q):
        return "title"
    if re.search(r"\b(?:doi|digital object identifier)\b", q):
        return "doi"
    if re.search(r"\b(?:publication year|published|what year|which year)\b", q):
        return "publication_year"
    if re.search(r"\b(?:keywords?|index terms)\b", q):
        return "keywords"
    if re.search(r"\b(?:limitation|future work|future direction|challenge|weakness)\b", q):
        return "future_work" if re.search(r"\bfuture\b", q) else "limitations"
    if re.search(r"\b(?:result|results|performance|score|achieve|evaluation|benchmark|dataset)\b", q):
        return "results"
    if re.search(r"\b(?:method|methodology|approach|architecture|design|training|procedure|mechanism)\b", q):
        return "methodology"
    if multiple_papers or re.search(r"\b(?:compare|comparison|differ|difference|across both|between the two|both papers)\b", q):
        return "comparison"
    return "general"


def classify_response_strategy(question: str, *, multiple_papers: bool, intent: str) -> str:
    """Choose prompt guidance without asserting that evidence is available."""
    if multiple_papers:
        return "multi_paper"
    if intent in {"title", "authors", "doi", "publication_year", "keywords", "abstract"}:
        return "direct_metadata"
    if re.search(r"\b(?:explain|relationship|relate|relates|related|why|impact|impacts|influence|influences|connect|connects)\b", question, flags=re.IGNORECASE):
        return "complex_synthesis"
    if intent in {"objective", "methodology", "results", "limitations", "future_work"} or re.search(
        r"\b(?:what role|define|definition|which method|what method|what dataset|what finding)\b",
        question,
        flags=re.IGNORECASE,
    ):
        return "extractable_fact"
    return "complex_synthesis"


def _lexical_scores(rows: list[tuple[float, SemanticChunk, str]], query: str) -> np.ndarray:
    if not rows:
        return np.empty(0, dtype=np.float32)
    key = tuple((chunk.chunk_id, chunk.source_hash) for _, chunk, _ in rows)
    cached = _LEXICAL_CACHE.get(key)
    if cached is None:
        vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True,
            max_features=100_000, dtype=np.float32,
        )
        try:
            matrix = vectorizer.fit_transform([chunk.chunk_text for _, chunk, _ in rows])
        except ValueError:
            return np.zeros(len(rows), dtype=np.float32)
        cached = (vectorizer, matrix)
        _LEXICAL_CACHE[key] = cached
        if len(_LEXICAL_CACHE) > _LEXICAL_CACHE_LIMIT:
            _LEXICAL_CACHE.popitem(last=False)
    else:
        _LEXICAL_CACHE.move_to_end(key)
    vectorizer, matrix = cached
    try:
        query_vector = vectorizer.transform([query])
    except ValueError:
        return np.zeros(len(rows), dtype=np.float32)
    return np.asarray((matrix @ query_vector.T).toarray()).reshape(-1)


def _section_preferences(db, document_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
    if not document_ids:
        return {}
    analyses = db.query(NLPAnalysis).filter(
        NLPAnalysis.document_id.in_(document_ids),
        NLPAnalysis.processing_version == PROCESSING_VERSION,
        NLPAnalysis.status.in_(("completed", "completed_with_warnings")),
    ).all()
    latest: dict[str, NLPAnalysis] = {}
    for analysis in analyses:
        current = latest.get(analysis.document_id)
        if current is None or (analysis.processed_at or analysis.created_at) > (current.processed_at or current.created_at):
            latest[analysis.document_id] = analysis
    return {identifier: item.sections or [] for identifier, item in latest.items()}


def _section_adjustment(chunk: SemanticChunk, sections: list[dict[str, Any]], intent: str) -> float:
    preferred = _PREFERRED_SECTIONS.get(intent, set())
    start = chunk.page_start or 1
    end = chunk.page_end or start
    on_preferred_section = False
    on_reference_section = False
    for section in sections:
        section_start = section.get("page_start")
        section_end = section.get("page_end")
        if not isinstance(section_start, int) or not isinstance(section_end, int):
            continue
        if start <= section_end and end >= section_start:
            name = str(section.get("name", "")).casefold().replace(" ", "_")
            on_preferred_section |= name in preferred or any(name.startswith(item + "_") for item in preferred)
            on_reference_section |= name in _REFERENCE_SECTIONS or name.startswith("references_") or name.startswith("bibliography_")
    if on_preferred_section:
        return 0.10
    if on_reference_section:
        return -0.22
    return 0.0


def _deduplicate(rows: list[tuple[float, SemanticChunk, str]]) -> list[tuple[float, SemanticChunk, str]]:
    result = []
    seen_exact: set[str] = set()
    prior_terms: list[set[str]] = []
    for row in rows:
        chunk = row[1]
        normalized = " ".join(_WORD.findall(chunk.chunk_text.casefold()))
        if not normalized or normalized in seen_exact:
            continue
        terms = set(normalized.split())
        duplicate = False
        for old in prior_terms:
            smaller = min(len(terms), len(old))
            if smaller and len(terms & old) / smaller >= 0.92:
                duplicate = True
                break
        if not duplicate:
            result.append(row)
            seen_exact.add(normalized)
            prior_terms.append(terms)
    return result


def retrieve_assistant_chunks(
    question: str,
    db,
    *,
    document_ids: list[str],
    top_k: int,
    minimum_similarity: float,
    intent: str,
    require_document_coverage: bool = False,
    stage_metrics: dict[str, float] | None = None,
) -> tuple[list[tuple[float, SemanticChunk, str]], float, dict[str, float]]:
    """RAG-only semantic/lexical ranking; shared Semantic Search is unchanged."""
    started = time.perf_counter()
    expanded = question + " " + _INTENT_TERMS.get(intent, "")
    retrieval_details: dict[str, float] = {}
    rows, embedding_ms = retrieve_chunks(
        expanded, db, document_ids=document_ids, top_k=100_000,
        minimum_similarity=minimum_similarity, ensure_document_coverage=False,
        timings=retrieval_details,
    )
    lexical_started = time.perf_counter()
    lexical = _lexical_scores(rows, expanded)
    lexical_ms = (time.perf_counter() - lexical_started) * 1000
    section_metadata_ms = 0.0
    rerank_ms = 0.0
    if rows:
        semantic_scores = np.asarray([item[0] for item in rows], dtype=np.float32)
        sem_min, sem_max = float(semantic_scores.min()), float(semantic_scores.max())
        sem_norm = (semantic_scores - sem_min) / (sem_max - sem_min) if sem_max > sem_min else np.ones_like(semantic_scores)
        lex_min, lex_max = float(lexical.min(initial=0.0)), float(lexical.max(initial=0.0))
        lex_norm = (lexical - lex_min) / (lex_max - lex_min) if lex_max > lex_min else np.zeros_like(lexical)
        section_started = time.perf_counter()
        sections = _section_preferences(db, document_ids)
        section_metadata_ms = (time.perf_counter() - section_started) * 1000
        rerank_started = time.perf_counter()
        reranked = []
        for index, (_, chunk, title) in enumerate(rows):
            # Weighted normalized scores, not reciprocal-rank fusion.
            score = 0.55 * float(sem_norm[index]) + 0.45 * float(lex_norm[index])
            score += _section_adjustment(chunk, sections.get(chunk.document_id, []), intent)
            reranked.append((score, chunk, title))
        reranked.sort(key=lambda item: (-item[0], item[1].document_id, item[1].chunk_index))
        reranked = _deduplicate(reranked)
        rerank_ms = (time.perf_counter() - rerank_started) * 1000
    else:
        reranked = []

    if require_document_coverage and len(document_ids) > 1:
        best: dict[str, tuple[float, SemanticChunk, str]] = {}
        for item in reranked:
            best.setdefault(item[1].document_id, item)
        covered = [best[identifier] for identifier in document_ids if identifier in best]
        covered_ids = {item[1].chunk_id for item in covered}
        remainder = [item for item in reranked if item[1].chunk_id not in covered_ids]
        reranked = covered + remainder

    final = reranked[:top_k]
    elapsed = (time.perf_counter() - started) * 1000
    timings = {
        "embedding_and_semantic_ms": round(embedding_ms, 2),
        "lexical_ranking_ms": round(lexical_ms, 2),
        "total_retrieval_ms": round(elapsed, 2),
        **retrieval_details,
        "section_metadata_lookup_ms": round(section_metadata_ms, 2),
        "hybrid_rerank_dedup_ms": round(rerank_ms, 2),
    }
    if stage_metrics is not None:
        stage_metrics.update(timings)
    logger.info("Assistant retrieval ranked %d candidates to %d passages for %d scoped papers (intent=%s)", len(rows), len(final), len(document_ids), intent)
    return final, elapsed, timings
