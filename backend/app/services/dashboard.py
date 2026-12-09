from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.comparison import PaperComparison
from app.models.document import Document
from app.models.knowledge import KnowledgeRun
from app.models.nlp_analysis import NLPAnalysis
from app.models.research_gap import ResearchGapRun
from app.models.semantic import SemanticChunk, SemanticIndexJob
from app.models.trends import TrendRun
from app.services.comparison import comparison_is_current, document_readiness
from app.services.knowledge import fingerprints_are_current as knowledge_fresh
from app.services.research_gaps import fingerprints_are_current as gaps_fresh
from app.services.trends import _document_vectors, _load_chunks, fingerprints_are_current as trends_fresh

_SUCCESS = ("completed", "completed_with_warnings")
_MATRIX_LIMIT = 30
_ACTIVITY_LIMIT = 50


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _safe_number(value: Any) -> float | None:
    try:
        numeric = float(value)
        return round(numeric, 3) if np.isfinite(numeric) else None
    except (TypeError, ValueError):
        return None


def _compatible_run(db: Session, model, fresh_check, eligible_ids: list[str]):
    """Return the newest successful, current run over exactly the full corpus."""
    if not eligible_ids:
        return None
    rows = db.scalars(
        select(model)
        .where(model.status.in_(_SUCCESS))
        .order_by(model.completed_at.desc(), model.created_at.desc())
        .limit(50)
    ).all()
    expected = set(eligible_ids)
    freshness_cache: dict[tuple[tuple[str, ...], str], bool] = {}
    for run in rows:
        if set(run.document_ids or []) != expected or len(run.document_ids or []) != len(expected):
            continue
        # A corpus can have many historical runs with identical source
        # fingerprints. Rebuilding the same full-corpus fingerprints for each
        # run needlessly re-hashes every paper; cache only for this response.
        fingerprint_key = (
            tuple(sorted(run.document_ids or [])),
            json.dumps(run.source_fingerprints or {}, sort_keys=True, separators=(",", ":"), default=str),
        )
        if fingerprint_key in freshness_cache:
            if freshness_cache[fingerprint_key]:
                return run
            continue
        try:
            is_current = fresh_check(db, run)
            freshness_cache[fingerprint_key] = is_current
            if is_current:
                return run
        except Exception:
            # A malformed old result must not take down the read-only overview.
            freshness_cache[fingerprint_key] = False
            continue
    return None


def _run_history_counts(db: Session, model) -> dict[str, int]:
    rows = db.scalars(select(model.status)).all()
    counts = Counter(rows)
    return {
        "completed": counts["completed"],
        "completed_with_warnings": counts["completed_with_warnings"],
        "failed": counts["failed"],
        "processing": counts["processing"],
        "queued": counts["queued"],
        "total": sum(counts.values()),
    }


def _page_buckets(documents: list[Document]) -> list[dict]:
    ranges = ((1, 5), (6, 10), (11, 20), (21, 40), (41, 80), (81, None))
    result = []
    for low, high in ranges:
        papers = [d for d in documents if d.page_count >= low and (high is None or d.page_count <= high)]
        if papers:
            result.append({"label": f"{low}+" if high is None else f"{low}–{high}", "paper_count": len(papers), "document_ids": [d.id for d in papers]})
    return result


def _compatible_knowledge_summary(run: KnowledgeRun | None, documents: list[Document]) -> dict:
    if run is None:
        return {"available": False, "scope_status": "no_current_full_corpus_run", "run": None, "concepts": [], "graph": None}
    result = run.result or {}
    docs = {doc.id: doc for doc in documents}
    evidence = {item.get("evidence_id"): item for item in result.get("evidence", []) if item.get("evidence_id")}
    concepts = []
    for concept in sorted(result.get("concepts", []), key=lambda item: (-int(item.get("document_frequency", 0)), -int(item.get("total_occurrences", 0)), item.get("normalized_name", "")))[:12]:
        source_ids = [identifier for identifier in concept.get("document_ids", []) if identifier in docs]
        evidence_preview = []
        for evidence_id in concept.get("evidence_ids", [])[:1]:
            item = evidence.get(evidence_id)
            if item and item.get("document_id") in docs:
                evidence_preview.append({key: item.get(key) for key in ("evidence_id", "document_id", "document_title", "chunk_id", "page_start", "page_end", "excerpt")})
        concepts.append({
            "name": concept.get("normalized_name"),
            "document_frequency": concept.get("document_frequency", 0),
            "total_occurrences": concept.get("total_occurrences", 0),
            "relevance_score": concept.get("relevance_score"),
            "scope": "shared" if int(concept.get("document_frequency", 0)) > 1 else "corpus_specific",
            "papers": [{"document_id": identifier, "title": docs[identifier].title} for identifier in source_ids[:6]],
            "evidence": evidence_preview,
        })
    graph = result.get("graph") or {}
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])
    degree: Counter[str] = Counter()
    for edge in edges:
        for endpoint in (edge.get("source"), edge.get("target")):
            if isinstance(endpoint, str) and endpoint.startswith("concept:"):
                degree[endpoint] += 1
    nodes_by_id = {node.get("id"): node for node in nodes}
    top_connected = []
    for node_id, count in degree.most_common(8):
        node = nodes_by_id.get(node_id, {})
        top_connected.append({"id": node_id, "label": node.get("label", node_id.removeprefix("concept:")), "degree": count, "document_frequency": node.get("document_frequency")})
    top_ids = {item["id"] for item in top_connected}
    preview_edges = [{
        "source": nodes_by_id.get(edge.get("source"), {}).get("label", edge.get("source")),
        "target": nodes_by_id.get(edge.get("target"), {}).get("label", edge.get("target")),
        "relationship_type": edge.get("relationship_type"),
        "weight": edge.get("weight"),
    } for edge in edges if edge.get("source") in top_ids or edge.get("target") in top_ids][:12]
    return {
        "available": True,
        "scope_status": "current_full_corpus",
        "run": {"run_id": run.id, "status": run.status, "completed_at": _iso(run.completed_at), "papers_analyzed": result.get("papers_analyzed"), "duration_ms": result.get("duration_ms")},
        "concept_count": result.get("concept_count", 0),
        "shared_concept_count": result.get("shared_concept_count", 0),
        "unique_concept_count": result.get("unique_concept_count", 0),
        "top_concepts": concepts,
        "entity_count_detected": result.get("entity_count", 0),
        "entity_count_returned": result.get("entities_returned", len(result.get("entities", []))),
        "entities_truncated": bool(result.get("entities_truncated")),
        "entity_categories_returned": [{"category": label, "entity_count": count} for label, count in Counter(item.get("label", "unknown") for item in result.get("entities", [])).most_common(12)],
        "graph": {
            "node_count": graph.get("node_count", len(nodes)),
            "edge_count": graph.get("edge_count", len(edges)),
            "nodes_truncated": bool(graph.get("nodes_truncated")),
            "edges_truncated": bool(graph.get("edges_truncated")),
            "top_connected_concepts": top_connected,
            "preview_edges": preview_edges,
            "relationship_note": "Edges describe extracted co-occurrence or paper association, not causation.",
        },
    }


def _compatible_trends_summary(run: TrendRun | None, documents: list[Document]) -> dict:
    if run is None:
        return {"available": False, "scope_status": "no_current_full_corpus_run", "run": None, "topics": [], "clusters": [], "projection": [], "publication_years": None}
    result = run.result or {}
    docs = {doc.id: doc for doc in documents}
    topics = []
    for topic in result.get("topics", [])[:12]:
        topics.append({
            "topic_id": topic.get("topic_id"),
            "label": topic.get("label"),
            "paper_count": topic.get("document_prevalence", len(topic.get("associated_papers", []))),
            "prevalence_percent": topic.get("prevalence_percent"),
            "top_terms": [item.get("term") for item in topic.get("top_terms", [])[:5]],
            "papers": [{"document_id": item.get("document_id"), "title": item.get("title"), "association_score": item.get("association_score")} for item in topic.get("associated_papers", [])[:8]],
        })
    clusters = []
    for cluster in result.get("clusters", [])[:12]:
        representative_ids = [identifier for identifier in cluster.get("representative_document_ids", []) if identifier in docs]
        clusters.append({"cluster_id": cluster.get("cluster_id"), "label": cluster.get("label"), "paper_count": cluster.get("size", len(cluster.get("document_ids", []))), "representative_papers": [{"document_id": identifier, "title": docs[identifier].title} for identifier in representative_ids]})
    projection = []
    for item in result.get("documents", [])[:_MATRIX_LIMIT]:
        if item.get("document_id") in docs and item.get("x") is not None and item.get("y") is not None:
            projection.append({"document_id": item["document_id"], "title": docs[item["document_id"]].title, "category": docs[item["document_id"]].category or "Unlabeled", "x": item["x"], "y": item["y"], "cluster_id": item.get("cluster_id"), "dominant_topic_id": item.get("dominant_topic_id")})
    years = result.get("publication_years") or {}
    documents_years = {item.get("document_id"): item.get("publication_year") for item in result.get("documents", [])}
    year_stats = Counter()
    for identifier in run.document_ids:
        detail = documents_years.get(identifier) or {}
        year = detail.get("year")
        if year is None:
            year_stats["unknown"] += 1
        elif detail.get("confidence") == "metadata":
            year_stats["confirmed"] += 1
        else:
            year_stats["source_cue"] += 1
    return {
        "available": True,
        "scope_status": "current_full_corpus",
        "run": {"run_id": run.id, "status": run.status, "completed_at": _iso(run.completed_at), "papers_analyzed": result.get("papers_analyzed"), "duration_ms": result.get("duration_ms")},
        "topic_count": result.get("topic_count", len(topics)),
        "topics": topics,
        "cluster_count": result.get("cluster_count", len(clusters)),
        "clusters": clusters,
        "projection": {"status": (result.get("projection") or {}).get("status"), "description": (result.get("projection") or {}).get("distance_note"), "points": projection},
        "similarity_note": "Cosine similarity is a computational indicator from normalized means of stored chunk embeddings; it is not a measure of scientific agreement.",
        "publication_years": {
            "confirmed_count": year_stats["confirmed"],
            "source_cue_count": year_stats["source_cue"],
            "unknown_count": year_stats["unknown"],
            "distribution": years.get("distribution", []),
            "scope_note": years.get("year_trend_note", "Selected-corpus year patterns only; upload dates are not used."),
        },
    }


def _similarity_matrix(db: Session, documents: list[Document], indexes: dict[str, SemanticIndexJob], limit: int) -> dict:
    selected = sorted(documents, key=lambda doc: (doc.title.casefold(), doc.id))[:limit]
    if not selected:
        return {"papers": [], "values": [], "available_papers": 0, "omitted_papers": 0, "status": "empty"}
    try:
        chunks = _load_chunks(db, [doc.id for doc in selected], indexes)
        ids, vectors, errors = _document_vectors(selected, chunks)
    except Exception:
        ids, vectors, errors = [], np.empty((0, 0)), {doc.id: ["vector_load_error"] for doc in selected}
    positions = {identifier: row for row, identifier in enumerate(ids)}
    papers = [{"document_id": doc.id, "title": doc.title, "category": doc.category or "Unlabeled", "page_count": doc.page_count, "chunk_count": len(chunks.get(doc.id, [])) if "chunks" in locals() else 0, "vector_available": doc.id in positions} for doc in selected]
    matrix = []
    for first in selected:
        row = []
        for second in selected:
            if first.id not in positions or second.id not in positions:
                row.append(None)
            else:
                row.append(round(float(np.dot(vectors[positions[first.id]], vectors[positions[second.id]])), 5))
        matrix.append(row)
    return {"papers": papers, "values": matrix, "available_papers": len(positions), "omitted_papers": max(0, len(documents) - len(selected)), "vector_warnings": len(errors), "status": "available" if len(positions) else "no_compatible_vectors"}


def _activity(db: Session, documents: list[Document], analyses: list[NLPAnalysis], indexes: list[SemanticIndexJob], comparisons: list[PaperComparison], knowledge_runs: list[KnowledgeRun], trend_runs: list[TrendRun], gap_runs: list[ResearchGapRun], limit: int) -> list[dict]:
    doc_titles = {doc.id: doc.title for doc in documents}
    events: list[dict] = []
    for doc in documents:
        events.append({"type": "pdf_uploaded", "status": "completed", "occurred_at": _iso(doc.created_at), "title": doc.title, "document_ids": [doc.id], "route": "/app/documents", "duration_ms": None})
    for analysis in analyses:
        events.append({"type": "nlp_analysis", "status": analysis.status, "occurred_at": _iso(analysis.processed_at or analysis.updated_at), "title": f"NLP analysis · {doc_titles.get(analysis.document_id, 'Document')}", "document_ids": [analysis.document_id], "route": "/app/nlp", "duration_ms": _safe_number((analysis.statistics or {}).get("duration_ms"))})
    for index in indexes:
        events.append({"type": "semantic_index", "status": index.status, "occurred_at": _iso(index.completed_at or index.updated_at), "title": f"Semantic indexing · {doc_titles.get(index.document_id, 'Document')}", "document_ids": [index.document_id], "route": "/app/search", "duration_ms": None})
    for model, route, label in ((comparisons, "/app/compare", "Paper comparison"), (knowledge_runs, "/app/knowledge", "Knowledge extraction"), (trend_runs, "/app/trends", "Topic and trend analysis"), (gap_runs, "/app/research-gaps", "Research-gap discovery")):
        for run in model:
            if isinstance(run, PaperComparison):
                duration = _safe_number((run.result or {}).get("generation_time_ms"))
                label_value = "Paper comparison"
            else:
                duration = _safe_number((run.result or {}).get("duration_ms"))
                label_value = label
            titles = [doc_titles[identifier] for identifier in (run.document_ids or []) if identifier in doc_titles]
            suffix = f" · {titles[0]}" if len(titles) == 1 else (f" · {len(titles)} papers" if titles else "")
            when = run.completed_at or run.created_at
            events.append({"type": label_value.casefold().replace(" ", "_"), "status": run.status, "occurred_at": _iso(when), "title": f"{label_value}{suffix}", "document_ids": run.document_ids or [], "route": route, "duration_ms": duration})
    return sorted((event for event in events if event["occurred_at"]), key=lambda item: item["occurred_at"], reverse=True)[:limit]


def build_dashboard_overview(db: Session, *, matrix_limit: int = 20, activity_limit: int = 20) -> dict:
    all_documents = db.scalars(select(Document).order_by(Document.title.asc(), Document.id.asc())).all()
    all_analyses = db.scalars(select(NLPAnalysis).order_by(NLPAnalysis.updated_at.desc(), NLPAnalysis.processed_at.desc())).all()
    latest_analysis: dict[str, NLPAnalysis] = {}
    for analysis in all_analyses:
        latest_analysis.setdefault(analysis.document_id, analysis)
    index_rows = db.scalars(select(SemanticIndexJob)).all()
    indexes = {item.document_id: item for item in index_rows}
    eligible_docs: list[Document] = []
    ready_data: dict[str, tuple[NLPAnalysis | None, SemanticIndexJob | None]] = {}
    ineligible_non_cv = 0
    cv_excluded = 0
    for doc in all_documents:
        eligible, reason, analysis, index = document_readiness(db, doc)
        if eligible:
            eligible_docs.append(doc)
            ready_data[doc.id] = (analysis, index)
            if analysis is not None:
                latest_analysis[doc.id] = analysis
        elif reason and ("CV" in reason or "résumé" in reason.casefold() or "resume" in reason.casefold()):
            cv_excluded += 1
        else:
            ineligible_non_cv += 1
    eligible_ids = sorted(doc.id for doc in eligible_docs)
    docs_by_id = {doc.id: doc for doc in all_documents}
    compatible_knowledge = _compatible_run(db, KnowledgeRun, knowledge_fresh, eligible_ids)
    compatible_trends = _compatible_run(db, TrendRun, trends_fresh, eligible_ids)
    compatible_gaps = _compatible_run(db, ResearchGapRun, gaps_fresh, eligible_ids)

    chunks = db.scalars(select(SemanticChunk).where(SemanticChunk.document_id.in_(eligible_ids), SemanticChunk.embedding_status == "indexed")).all() if eligible_ids else []
    chunks_by_doc = Counter(item.document_id for item in chunks)
    page_counts = Counter(doc.page_count for doc in eligible_docs)
    categories = Counter((doc.category or "Unlabeled") for doc in eligible_docs)
    analysis_status = Counter(latest_analysis[doc.id].status if doc.id in latest_analysis else "missing" for doc in eligible_docs)
    index_status = Counter(indexes[doc.id].status if doc.id in indexes else "missing" for doc in eligible_docs)
    category_distribution = [{"label": label, "paper_count": count} for label, count in categories.most_common(20)]

    nlp_keyword_docs: dict[str, dict[str, Any]] = defaultdict(lambda: {"frequency": 0, "papers": {}})
    entity_type_counts: Counter[str] = Counter()
    nlp_entity_rows = 0
    for doc in eligible_docs:
        analysis = latest_analysis.get(doc.id)
        if not analysis:
            continue
        for keyword in analysis.keywords or []:
            term = str(keyword.get("term", "")).strip()
            if not term:
                continue
            row = nlp_keyword_docs[term.casefold()]
            row["term"] = term
            frequency = int(keyword.get("frequency", 1) or 1)
            row["frequency"] += frequency
            row["papers"][doc.id] = docs_by_id[doc.id].title
        for entity in analysis.entities or []:
            nlp_entity_rows += 1
            entity_type_counts[str(entity.get("label") or entity.get("entity_type") or "unknown")] += 1
    top_keywords = sorted(nlp_keyword_docs.values(), key=lambda item: (-len(item["papers"]), -item["frequency"], item["term"].casefold()))[:12]
    keyword_rows = [{"term": item["term"], "frequency": item["frequency"], "document_frequency": len(item["papers"]), "papers": [{"document_id": identifier, "title": title} for identifier, title in list(item["papers"].items())[:5]]} for item in top_keywords]

    comparison_runs = db.scalars(select(PaperComparison).order_by(PaperComparison.created_at.desc()).limit(50)).all()
    knowledge_runs = db.scalars(select(KnowledgeRun).order_by(KnowledgeRun.created_at.desc()).limit(50)).all()
    trend_runs = db.scalars(select(TrendRun).order_by(TrendRun.created_at.desc()).limit(50)).all()
    gap_runs = db.scalars(select(ResearchGapRun).order_by(ResearchGapRun.created_at.desc()).limit(50)).all()
    comparison_counts = Counter(db.scalars(select(PaperComparison.status)).all())
    recent_comparisons = []
    for run in comparison_runs[:6]:
        result = run.result or {}
        titles = [docs_by_id[item].title for item in run.document_ids if item in docs_by_id]
        is_stale = bool(run.result) and not comparison_is_current(db, run)
        pairs = [] if is_stale else result.get("pairwise_similarity", [])[:10]
        recent_comparisons.append({"run_id": run.id, "status": run.status, "created_at": _iso(run.created_at), "completed_at": _iso(run.completed_at), "papers": titles, "paper_count": len(run.document_ids), "similarities": pairs, "generation_time_ms": _safe_number(result.get("generation_time_ms")), "is_stale": is_stale, "historical_note": "Saved inputs changed; the original result remains available in Compare Papers." if is_stale else None})

    gap_result = compatible_gaps.result or {} if compatible_gaps else {}
    gap_evidence = {item.get("evidence_id"): item for item in gap_result.get("evidence", [])}
    gap_candidates = []
    for candidate in gap_result.get("candidates", [])[:5]:
        evidence_items = []
        for evidence_id in candidate.get("evidence_ids", [])[:2]:
            item = gap_evidence.get(evidence_id)
            if item:
                evidence_items.append({key: item.get(key) for key in ("evidence_id", "document_id", "paper_title", "chunk_id", "page_start", "page_end", "excerpt")})
        gap_candidates.append({"candidate_id": candidate.get("candidate_id"), "title": candidate.get("title"), "category": candidate.get("category"), "priority_score": candidate.get("priority_score"), "evidence_count": len(candidate.get("evidence_ids", [])), "papers": candidate.get("related_papers", [])[:6], "evidence": evidence_items, "scope_note": "Selected-corpus candidate; score is a heuristic, not novelty probability or scientific correctness."})

    # Use saved current vectors for the bounded pairwise matrix. The same
    # aggregation routine powers saved Trend runs; embeddings are never rebuilt.
    matrix = _similarity_matrix(db, eligible_docs, indexes, matrix_limit)

    page_distribution = _page_buckets(eligible_docs)
    chunk_distribution = [{"document_id": doc.id, "title": doc.title, "category": doc.category or "Unlabeled", "chunk_count": chunks_by_doc.get(doc.id, 0)} for doc in sorted(eligible_docs, key=lambda item: (-chunks_by_doc.get(item.id, 0), item.title.casefold()))[:20]]
    categories_saved = {"documents": {key: value for key, value in sorted(Counter(doc.processing_status for doc in all_documents).items())}, "research_papers": {"eligible": len(eligible_docs), "incomplete_or_unindexed": ineligible_non_cv, "cv_or_resume_excluded": cv_excluded}, "nlp_latest": dict(analysis_status), "semantic_index": dict(index_status)}

    completed_nlp = sum(value for key, value in analysis_status.items() if key in _SUCCESS)
    nlp_counts_all = Counter(analysis.status for analysis in all_analyses)
    stats = {
        "total_uploaded_documents": len(all_documents),
        "eligible_research_papers": len(eligible_docs),
        "completed_nlp_research_papers": completed_nlp,
        "latest_completed_nlp_analysis_documents": completed_nlp,
        "completed_nlp_analysis_records_all_documents": nlp_counts_all["completed"],
        "completed_nlp_warning_records_all_documents": nlp_counts_all["completed_with_warnings"],
        "nlp_completed_with_warnings_research_papers": analysis_status["completed_with_warnings"],
        "nlp_failed_research_papers": analysis_status["failed"],
        "nlp_processing_research_papers": analysis_status["processing"] + analysis_status["queued"],
        "indexed_research_papers": sum(1 for doc in eligible_docs if indexes.get(doc.id) and indexes[doc.id].status == "indexed" and chunks_by_doc.get(doc.id, 0) > 0),
        "research_page_total": sum(max(0, doc.page_count) for doc in eligible_docs),
        "research_semantic_chunk_total": sum(chunks_by_doc.values()),
        "completed_comparison_runs": comparison_counts["completed"],
        "completed_knowledge_runs": _run_history_counts(db, KnowledgeRun)["completed"],
        "completed_trend_runs": _run_history_counts(db, TrendRun)["completed"],
        "completed_research_gap_runs": _run_history_counts(db, ResearchGapRun)["completed"],
        "nlp_records_by_status_all_documents": dict(nlp_counts_all),
    }

    activity = _activity(db, all_documents, list(latest_analysis.values()), index_rows, comparison_runs, knowledge_runs, trend_runs, gap_runs, activity_limit)
    return {
        "generated_at": datetime.now(timezone.utc),
        "corpus": {
            "statistics": stats,
            "processing": categories_saved,
            "page_count_distribution": page_distribution,
            "stored_category_composition": category_distribution,
            "category_note": "Stored upload category labels only; not independently verified research domains.",
            "semantic_chunks_by_paper": chunk_distribution,
            "semantic_chunk_distribution_limit": 20,
            "paper_categories": [{"document_id": doc.id, "title": doc.title, "category": doc.category or "Unlabeled"} for doc in eligible_docs[:500]],
            "paper_category_index_truncated": len(eligible_docs) > 500,
        },
        "analyses": {
            "run_counts": {
                "comparisons": _run_history_counts(db, PaperComparison),
                "knowledge": _run_history_counts(db, KnowledgeRun),
                "trends": _run_history_counts(db, TrendRun),
                "research_gaps": _run_history_counts(db, ResearchGapRun),
            },
            "nlp": {"eligible_paper_count": len(eligible_docs), "analysis_record_entity_count": nlp_entity_rows, "top_keywords": keyword_rows, "entity_categories_from_latest_saved_analyses": [{"category": label, "count": count} for label, count in entity_type_counts.most_common(12)]},
            "knowledge": _compatible_knowledge_summary(compatible_knowledge, eligible_docs),
            "trends": _compatible_trends_summary(compatible_trends, eligible_docs),
            "similarity_matrix": matrix,
            "comparisons": {"status_counts": dict(comparison_counts), "recent": recent_comparisons},
            "research_gaps": {
                "available": bool(compatible_gaps),
                "scope_status": "current_full_corpus" if compatible_gaps else "no_current_full_corpus_run",
                "run": ({"run_id": compatible_gaps.id, "completed_at": _iso(compatible_gaps.completed_at), "papers_analyzed": len(compatible_gaps.document_ids), "duration_ms": gap_result.get("duration_ms")} if compatible_gaps else None),
                "candidate_count": gap_result.get("candidate_count", 0),
                "category_distribution": gap_result.get("category_distribution", {}),
                "candidates": gap_candidates,
                "integrity_note": "Selected-corpus hypotheses only. Scores are not probabilities of novelty or scientific correctness; review cited passages and broader literature.",
            },
        },
        "activity": activity,
        "limits": {"similarity_matrix_max_papers": _MATRIX_LIMIT, "activity_max_items": _ACTIVITY_LIMIT, "top_keywords": 12, "top_concepts": 12, "top_topics": 12, "recent_comparisons": 6},
}
