from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from uuid import uuid4

import numpy as np
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.comparison import PaperComparison
from app.models.document import Document, utc_now
from app.models.knowledge import KnowledgeRun
from app.models.nlp_analysis import NLPAnalysis
from app.models.research_gap import ResearchGapRun
from app.models.semantic import SemanticChunk, SemanticIndexJob
from app.models.trends import TrendRun
from app.schemas.research_gaps import GapCategory
from app.services.comparison import document_readiness, list_candidates
from app.services.freshness import document_metadata_hash
from app.services.knowledge import _source_fingerprint, normalize_concept
from app.services.semantic.embeddings import vector_from_blob
from app.services.semantic.indexing import source_hash
from app.services.trends import fingerprints_are_current as trend_fingerprints_are_current, _fingerprint as trend_fingerprint

logger = logging.getLogger("contextiq.research_gaps")

_ACTIVE_RUNS: set[str] = set()
_ACTIVE_LOCK = threading.Lock()
_RUN_LIMIT = 15
_EVIDENCE_LIMIT = 300
_ANALYSIS_VERSION = "research-gaps-v2.3"
_WEIGHTS = {
    "evidence_strength": 0.35,
    "reported_limitation_support": 0.25,
    "corpus_coverage_gap": 0.15,
    "semantic_relevance": 0.15,
    "future_work_support": 0.10,
}
_SENTENCE_RE = re.compile(r"[^.!?]+(?:[.!?]+|$)", re.S)
_HEADING_RE = re.compile(
    r"(?i)^\s*(?:\d+(?:\.\d+)*\s+)?(abstract|introduction|background|related work|method(?:ology)?|materials and methods|experiments?|evaluation|results|discussion|conclusions?|limitations?|future work|future research|open challenges|challenges and future directions|references|bibliography|acknowledg(?:e)?ments)\s*[:.]?\s*$"
)
_NEGATED_GAP_RE = re.compile(r"\b(?:not a limitation|no limitations? (?:were|was) (?:identified|observed)|not limited|without limitations?)\b", re.I)
_REFERENCE_ONLY_RE = re.compile(r"^\s*(?:\[?\d{1,3}\]?\s+|references?\b|bibliography\b|https?://|doi\s*:)", re.I)
_BIBLIOGRAPHIC_SENTENCE_RE = re.compile(r"(?i)\b(?:inter[- ]national\s+workshop|(?:international\s+)?conference\s+on|workshop\s+on|journal\s+of|proceedings\s+of)\b|\b(?:vol(?:ume)?|pp?)\.?\s*\d+|:\s*(?:review|survey|overview)\s+and\s+(?:open\s+)?challenges\b|^[A-Z][A-Za-z'’-]+(?:\s+[A-Z][A-Za-z'’-]+){0,2}\s+[A-Z](?:[.,]\s*)")
_RUNNING_HEADER_RE = re.compile(r"(?i)^\s*[A-Z][A-Za-z& -]{1,40}\s*\((?:19|20)\d{2}\)\s*\d+\s*:\s*\d+\s+")
_DIRECT_FUTURE_RE = re.compile(
    r"\b(?:we|our work|our study|this work|this study|the authors)\s+(?:plan|intend|will|aim|propose|recommend|suggest|expect)\b[^.!?]{0,180}\b(?:future|further|investigat\w*|explor\w*|evaluat\w*|research|work|study|test\w*)\b|"
    r"\b(?:future work|future research|further investigation|further research)\s+(?:should|must|needs? to|is needed|is required|will|can|could|may)\b|"
    r"\b(?:we leave|remains? for future work|future work will)\b",
    re.I,
)
_EXPLICIT_LIMIT_RE = re.compile(
    r"\b(?:major|main|key|important|important remaining)?\s*limitations?\s+(?:of\s+(?:this|our)\s+(?:study|work|approach|method|evaluation|dataset)|(?:is|are|was|were|include|includes|included|remain|remains))\b|"
    r"\b(?:this|our)\s+(?:study|work|approach|method|evaluation|dataset|experiments?)\s+(?:is|was|are|were|has|have|remains?)\s+(?:limited|constrained|unable|not\s+(?:evaluate|test|validate|address|consider|include|cover))\b|"
    r"\b(?:limited|small|narrow|single)\s+(?:dataset|sample|evaluation|benchmark|testing environment|experimental setting)\b|"
    r"\b(?:not|never)\s+(?:evaluated|tested|validated|addressed|considered|covered|measured)\b|"
    r"\b(?:lack of|limited access to|absence of)\s+(?:a\s+|an\s+|the\s+)?(?:dataset|data|evaluation|benchmark|generalizability|generalization|explainability|interpretability|validation|testing|diverse|real-world)\b",
    re.I,
)
_UNRESOLVED_RE = re.compile(
    r"\b(?:remain(?:s)?|still)\s+(?:unaddressed|unexplored|unresolved|challenging|an? open (?:question|challenge)|an? challenge)\b|"
    r"\bopen\s+(?:research\s+)?(?:challenge|problem|question)s?\b|"
    r"\b(?:challenge|problem|question)s?\s+(?:remain|remains|are|is)\s+(?:open|unresolved|unaddressed|unexplored)\b|"
    r"\brequires?\s+further\s+research\b",
    re.I,
)
_DATASET_WORDS = re.compile(r"\b(dataset|data set|corpus|benchmark|sample|evaluation|generaliz|validation|testing|experiment|metric)\b", re.I)
_METHOD_WORDS = re.compile(r"\b(method|methodolog|approach|algorithm|architecture|framework|model|technique|pipeline)\b", re.I)
_TECH_INTEGRATION_RE = re.compile(r"\b(?:integrat\w*|combin\w*|interoperab\w*|cross[- ]domain|joint(?:ly)?\s+(?:use|evaluat))\b", re.I)
_COUNTER_SIGNAL_RE = re.compile(r"\b(?:however|in contrast|contrary|whereas|did not|does not|no significant|failed to|not improve|not generaliz|opposite|inconsistent|remains unresolved|not address(?:ed)?|did not address)\b", re.I)
_STOP = set("a an the and or for to of in on at by from with without into about against as is are was were be been being this that these those we our their they it its can could should would may might will has have had do does did not no more most very further future work research study paper authors approach method methods model system data dataset evaluation result results include including use used using remains remain open challenge challenges limitation limitations state stated reports report suggests suggested indicates found shows show compared however therefore their than other only several many all selected within corpus".split())
_ABSTENTION = (
    "No research-gap candidates met the configured evidence requirements for this selection. "
    "This does not mean no research gaps exist."
)


class ResearchGapInputError(ValueError):
    pass


def reserve_run(run_id: str) -> bool:
    with _ACTIVE_LOCK:
        if _ACTIVE_RUNS:
            return False
        _ACTIVE_RUNS.add(run_id)
        return True


def release_run(run_id: str) -> None:
    with _ACTIVE_LOCK:
        _ACTIVE_RUNS.discard(run_id)


def active_runs() -> bool:
    with _ACTIVE_LOCK:
        return bool(_ACTIVE_RUNS)


def _gap_fingerprint(document: Document, analysis: NLPAnalysis, index: SemanticIndexJob) -> dict:
    base = _source_fingerprint(document, analysis, index)
    return {**base, "document_metadata_hash": document_metadata_hash(document), "analysis_version": _ANALYSIS_VERSION}


def _inputs(db: Session, document_ids: list[str]):
    documents, analyses, indexes, fingerprints = [], {}, {}, {}
    for identifier in document_ids:
        document = db.get(Document, identifier)
        if document is None:
            raise ResearchGapInputError("A selected paper was deleted")
        eligible, reason, _, index = document_readiness(db, document)
        analysis = db.scalar(select(NLPAnalysis).where(
            NLPAnalysis.document_id == identifier,
            NLPAnalysis.processing_version == "nlp-v2",
            NLPAnalysis.status.in_(["completed", "completed_with_warnings"]),
        ).order_by(NLPAnalysis.processed_at.desc()))
        if not eligible or analysis is None or index is None or index.status != "indexed":
            raise ResearchGapInputError(reason or "A current NLP v2 analysis and semantic index are required")
        documents.append(document)
        analyses[identifier] = analysis
        indexes[identifier] = index
        fingerprints[identifier] = _gap_fingerprint(document, analysis, index)
    return documents, analyses, indexes, fingerprints


def _section_from_analysis(analysis: NLPAnalysis | None, page: int | None) -> str | None:
    if analysis is None or page is None:
        return None
    matches = []
    for item in analysis.sections or []:
        try:
            start = int(item["page_start"]); end = int(item.get("page_end") or start)
        except (KeyError, TypeError, ValueError):
            continue
        if start <= page <= end:
            name = normalize_concept(item.get("name", "")).replace(" ", "_")
            matches.append((end - start, -start, name))
    if not matches:
        return None
    research_sections = [item for item in matches if not re.search(r"reference|bibliograph|works_cited|acknowledg|author_keywords", item[2], re.I)]
    if research_sections:
        return min(research_sections)[2]
    return min(matches)[2]


def _heading_sections(chunks: list[SemanticChunk], analysis: NLPAnalysis | None = None) -> list[tuple[SemanticChunk, list[tuple[int, int, str]]]]:
    section = "unknown"
    rows = []
    for chunk in chunks:
        mapped_section = _section_from_analysis(analysis, chunk.page_start)
        if mapped_section:
            section = mapped_section
        spans = []
        cursor = 0
        for line in chunk.chunk_text.splitlines(keepends=True):
            match = _HEADING_RE.match(line.strip())
            if match:
                section = normalize_concept(match.group(1)).replace(" ", "_")
            spans.append((cursor, cursor + len(line), section))
            cursor += len(line)
        rows.append((chunk, spans))
    return rows


def _section_at(spans: list[tuple[int, int, str]], position: int) -> str:
    return next((section for start, end, section in spans if start <= position < end), spans[-1][2] if spans else "unknown")


def _normalize_sentence(text: str) -> str:
    return normalize_concept(re.sub(r"[^\w\s]", " ", text))


def _category(sentence: str, section: str) -> tuple[str, str] | None:
    if section in {"references", "bibliography", "acknowledgments"}:
        return None
    cue_text = re.sub(r"(?<=\w)-\s+(?=[a-z])", "", sentence)
    if _NEGATED_GAP_RE.search(cue_text) or _REFERENCE_ONLY_RE.search(cue_text) or _BIBLIOGRAPHIC_SENTENCE_RE.search(cue_text):
        return None
    # Skip survey/review descriptions of the paper's outline and generic research aims.
    if re.search(r"\b(?:in this section|section\s+(?:\d+|[ivx]+).{0,60}\b(?:concludes|highlights|presents|discusses|describes|summarizes)|this paper aims|we aim to identify|we hope to identify|we provide a|we present the structure|identify gaps and issues that require further research|identify gaps and open questions|in the (?:following|subsequent) sections?\b.{0,120}\b(?:we|this paper)\s+will\s+(?:explore|discuss|present|describe|summarize)|the remainder of this paper\b)", cue_text, re.I):
        return None
    future = _DIRECT_FUTURE_RE.search(cue_text)
    explicit_limit = _EXPLICIT_LIMIT_RE.search(cue_text)
    unresolved = _UNRESOLVED_RE.search(cue_text)
    if future:
        category = "technology_integration_opportunity" if _TECH_INTEGRATION_RE.search(cue_text) else "future_research_opportunity"
        return category, "author_stated_future_work"
    if explicit_limit:
        category = "dataset_evaluation_gap" if _DATASET_WORDS.search(cue_text) and not _METHOD_WORDS.search(cue_text) else "methodological_gap"
        return category, "author_stated_limitation"
    if unresolved:
        # Integration claims are only emitted when the paper itself states the
        # combination/interoperability issue; cross-paper candidates need two papers.
        category = "technology_integration_opportunity" if _TECH_INTEGRATION_RE.search(cue_text) else "unresolved_research_question"
        return category, "author_stated_unresolved_challenge"
    return None


def _context_excerpt(text: str, start: int, end: int, max_chars: int = 1100) -> str:
    matches = list(_SENTENCE_RE.finditer(text))
    containing = next((i for i, match in enumerate(matches) if match.start() <= start < match.end()), None)
    if containing is None:
        return re.sub(r"\s+", " ", text[start:end]).strip()[:max_chars]
    first = max(0, containing - 1)
    last = min(len(matches), containing + 2)
    excerpt = re.sub(r"\s+", " ", text[matches[first].start():matches[last - 1].end()]).strip()
    if len(excerpt) <= max_chars:
        return excerpt
    left = max(matches[first].start(), start - max_chars // 3)
    right = min(matches[last - 1].end(), left + max_chars)
    return re.sub(r"\s+", " ", text[left:right]).strip()


def _extract_passage_candidates(documents: list[Document], chunks_by_doc: dict[str, list[SemanticChunk]], analyses: dict[str, NLPAnalysis] | None = None) -> list[dict]:
    rows, seen = [], set()
    for document in documents:
        for chunk, section_spans in _heading_sections(chunks_by_doc[document.id], (analyses or {}).get(document.id)):
            for match in _SENTENCE_RE.finditer(chunk.chunk_text):
                section = _section_at(section_spans, match.start())
                if section in {"references", "bibliography", "acknowledgments"}:
                    continue
                source_sentence = re.sub(r"\s+", " ", match.group(0)).strip()
                sentence = re.sub(r"(?<=\w)-\s+(?=[a-z])", "", source_sentence)
                sentence = _RUNNING_HEADER_RE.sub("", sentence).strip()
                # Chunks can begin in the middle of a page sentence. Do not
                # promote obvious lowercase fragments into research claims.
                if not sentence[:1].isalpha() or sentence[:1].islower() or len(sentence) < 45 or len(sentence) > 1100 or _REFERENCE_ONLY_RE.search(sentence):
                    continue
                classification = _category(sentence, section)
                if classification is None:
                    continue
                category, evidence_type = classification
                key = (document.id, category, _normalize_sentence(sentence))
                if key in seen:
                    continue
                seen.add(key)
                excerpt = _context_excerpt(chunk.chunk_text, match.start(), match.end())
                excerpt_for_match = re.sub(r"(?<=\w)-\s+(?=[a-z])", "", excerpt)
                if sentence not in excerpt_for_match or len(excerpt) > 1100:
                    excerpt = source_sentence
                rows.append({
                    "document_id": document.id,
                    "document_title": document.title,
                    "chunk_id": chunk.chunk_id,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "sentence": sentence,
                    "excerpt": excerpt,
                    "section": section,
                    "category": category,
                    "evidence_type": evidence_type,
                    "chunk": chunk,
                })
    return rows


def _token_set(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z][a-z0-9-]{2,}", text.casefold()) if token not in _STOP}


def _similarity(left: str, right: str) -> float:
    first, second = _token_set(left), _token_set(right)
    jaccard = len(first & second) / max(1, len(first | second))
    sequence = SequenceMatcher(None, _normalize_sentence(left), _normalize_sentence(right)).ratio()
    return max(jaccard, sequence * 0.75)


def _candidate_groups(rows: list[dict]) -> list[list[dict]]:
    groups: list[list[dict]] = []
    for row in rows:
        for group in groups:
            if group[0]["category"] == row["category"]:
                for existing in group:
                    similarity = _similarity(row["sentence"], existing["sentence"])
                    left, right = _token_set(row["sentence"]), _token_set(existing["sentence"])
                    domain_terms = {"iot", "cybersecurity", "blockchain", "cloud", "kubernetes", "transformer", "bert", "network", "healthcare", "finance"}
                    left_domains, right_domains = left & domain_terms, right & domain_terms
                    if left_domains and right_domains and left_domains.isdisjoint(right_domains):
                        continue
                    issue_dimensions = (
                        {"dataset", "benchmark", "evaluation", "sample", "testing", "metric"},
                        {"method", "methodology", "algorithm", "architecture", "framework", "pipeline"},
                        {"computation", "computational", "memory", "runtime", "latency", "energy", "resource"},
                        {"security", "privacy", "adversarial", "attack", "threat"},
                    )
                    if any((left & dimension) and (right & dimension) and (left & dimension).isdisjoint(right & dimension) for dimension in issue_dimensions):
                        continue
                    shared = len(left & right)
                    same_paper_issue = row["document_id"] == existing["document_id"] and shared >= 3 and shared / max(1, len(left | right)) >= 0.22
                    if similarity >= 0.72 or same_paper_issue:
                        group.append(row)
                        break
                else:
                    continue
                break
        else:
            groups.append([row])
    # Exact repeated passages are removed earlier; preserve distinct source
    # statements from one paper while bounding evidence to ten passages.
    normalized = []
    for group in groups:
        per_document: dict[str, list[dict]] = defaultdict(list)
        for row in group:
            if len(per_document[row["document_id"]]) < 2:
                per_document[row["document_id"]].append(row)
        normalized.append(sorted((row for values in per_document.values() for row in values), key=lambda row: (row["document_title"].casefold(), row["document_id"], row["sentence"]))[:10])
    return normalized


def _new_evidence(row: dict, evidence: list[dict], seen: dict[tuple, str]) -> str:
    key = (row["document_id"], row["chunk_id"], row["page_start"], row["page_end"], row["excerpt"])
    if key not in seen:
        identifier = f"G{len(evidence) + 1}"
        seen[key] = identifier
        evidence.append({
            "evidence_id": identifier,
            "document_id": row["document_id"],
            "paper_title": row["document_title"],
            "chunk_id": row["chunk_id"],
            "page_start": row["page_start"],
            "page_end": row["page_end"],
            "excerpt": row["excerpt"],
            "evidence_type": row["evidence_type"],
            "section": row["section"],
        })
    return seen[key]


def _compatible_context(db: Session, ids: list[str], fingerprints: dict) -> dict:
    selected = set(ids)
    knowledge = None
    knowledge_fingerprints = {identifier: {key: value for key, value in current.items() if key not in {"document_metadata_hash", "analysis_version"}} for identifier, current in fingerprints.items()}
    for run in db.scalars(select(KnowledgeRun).where(KnowledgeRun.status == "completed").order_by(KnowledgeRun.created_at.desc())).all():
        if set(run.document_ids) == selected and run.source_fingerprints == knowledge_fingerprints:
            knowledge = run
            break

    trends = None
    for run in db.scalars(select(TrendRun).where(TrendRun.status == "completed").order_by(TrendRun.created_at.desc())).all():
        if set(run.document_ids) == selected and trend_fingerprints_are_current(db, run):
            trends = run
            break

    comparisons = []
    for run in db.scalars(select(PaperComparison).where(PaperComparison.status == "completed").order_by(PaperComparison.created_at.desc())).all():
        run_ids = set(run.document_ids)
        if len(run_ids) < 2 or not run_ids.issubset(selected) or not run.result:
            continue
        if any(run.source_fingerprints.get(identifier) != fingerprints[identifier]["semantic_source_hash"] for identifier in run_ids):
            continue
        evidence_by_id = {item.get("evidence_id"): item for item in run.result.get("evidence", []) if item.get("evidence_id")}
        safe_observations = []
        for claim in run.result.get("claims", []):
            refs = [evidence_by_id.get(ref) for ref in claim.get("evidence_ids", [])]
            resolved = []
            for item in refs:
                if not item or item.get("document_id") not in run_ids:
                    continue
                chunk = db.get(SemanticChunk, item.get("chunk_id"))
                passage = str(item.get("passage") or "")
                if (chunk and chunk.document_id == item.get("document_id") and chunk.page_start == item.get("page_start")
                        and chunk.page_end == item.get("page_end") and passage
                        and re.sub(r"\s+", " ", passage).strip() in re.sub(r"\s+", " ", chunk.chunk_text).strip()):
                    resolved.append({"document_id": item["document_id"], "document_title": (db.get(Document, item["document_id"]).title if db.get(Document, item["document_id"]) else item.get("title", "Research paper")),
                                     "chunk_id": chunk.chunk_id, "page_start": chunk.page_start, "page_end": chunk.page_end,
                                     "excerpt": passage, "section": "comparison_citation", "evidence_type": "comparison_secondary_context"})
            if resolved and len(resolved) == len(refs):
                safe_observations.append({"dimension": claim.get("dimension"), "relation": claim.get("relation"),
                                          "claim_kind": claim.get("claim_kind"), "statement": claim.get("statement", ""),
                                          "evidence": resolved, "claim_is_secondary_unverified_context": True})
        comparisons.append({"run_id": run.id, "document_ids": run.document_ids,
                           "validated_primary_passage_link_count": sum(len(item["evidence"]) for item in safe_observations),
                           "observations": safe_observations})
        if len(comparisons) >= 10:
            break

    return {
        "knowledge_run_id": knowledge.id if knowledge else None,
        "knowledge_concept_count": len((knowledge.result or {}).get("concepts", [])) if knowledge else 0,
        "trend_run_id": trends.id if trends else None,
        "trend_topic_count": len((trends.result or {}).get("topics", [])) if trends else 0,
        "comparison_runs": comparisons,
        "comparison_claims_are_secondary_context_only": True,
    }


def _topic_and_concept_context(doc_ids: list[str], rows: list[dict], analyses: dict[str, NLPAnalysis], compatible: dict, db: Session) -> tuple[dict, dict]:
    terms_by_doc: dict[str, list[str]] = {}
    for identifier in doc_ids:
        values = []
        for item in analyses[identifier].keywords or []:
            term = str(item.get("term", "")).strip()
            if term and term not in values:
                values.append(term)
        metadata = analyses[identifier].extracted_metadata or {}
        for term in metadata.get("author_keywords", []) if isinstance(metadata.get("author_keywords", []), list) else []:
            term = str(term).strip()
            if term and term.casefold() not in {value.casefold() for value in values}:
                values.append(term)
        for item in analyses[identifier].technical_concepts or []:
            term = str(item.get("name") or item.get("text") or item.get("normalized_name") or "").strip() if isinstance(item, dict) else str(item).strip()
            if term and term.casefold() not in {value.casefold() for value in values}:
                values.append(term)
        terms_by_doc[identifier] = values
    concepts = {}
    if compatible.get("knowledge_run_id"):
        run = db.get(KnowledgeRun, compatible["knowledge_run_id"])
        for concept in (run.result or {}).get("concepts", []):
            concepts[concept["normalized_name"]] = concept

    topic_result = {}
    if compatible.get("trend_run_id"):
        run = db.get(TrendRun, compatible["trend_run_id"])
        topic_result = (run.result or {}).get("topics", [])
    return {"terms_by_doc": terms_by_doc, "concepts": concepts}, {"topics": topic_result}


def _related_concepts(rows: list[dict], terms_by_doc: dict[str, list[str]], concepts: dict, limit: int = 8) -> list[dict]:
    sentence = " ".join(row["sentence"] for row in rows)
    found = []
    if concepts:
        for name, concept in concepts.items():
            if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", sentence, re.I):
                found.append({"name": name, "document_frequency": concept["document_frequency"], "relevance_score": concept["relevance_score"], "source": "compatible saved knowledge extraction"})
    else:
        for doc_id in sorted({row["document_id"] for row in rows}):
            for term in terms_by_doc.get(doc_id, []):
                if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", sentence, re.I) and not any(item["name"].casefold() == term.casefold() for item in found):
                    found.append({"name": term, "document_frequency": None, "relevance_score": None, "source": "saved per-paper NLP keywords"})
    return found[:limit]


def _related_topics(rows: list[dict], topics: list[dict]) -> list[dict]:
    document_ids = {row["document_id"] for row in rows}
    related = []
    for topic in topics:
        supporting = [paper for paper in topic.get("associated_papers", []) if paper.get("document_id") in document_ids]
        if supporting:
            related.append({"topic_id": topic["topic_id"], "label": topic["label"], "association_documents": [item["document_id"] for item in supporting]})
    return related[:5]


def _rank_score(rows: list[dict], category: str, concepts: list[dict], doc_count: int, semantic_score: float | None) -> tuple[float, dict]:
    paper_count = len({row["document_id"] for row in rows})
    evidence_strength = 50 * min(len(rows) / 3, 1) + 50 * min(paper_count / 2, 1)
    limitation = 100.0 if any(row["evidence_type"] == "author_stated_limitation" for row in rows) else None
    future = 100.0 if any(row["evidence_type"] == "author_stated_future_work" for row in rows) else None
    coverage_values = [1 - min(item["document_frequency"] / doc_count, 1) for item in concepts if doc_count and item.get("document_frequency") is not None]
    coverage = 100 * float(np.mean(coverage_values)) if coverage_values else None
    semantic = 100 * semantic_score if semantic_score is not None else None
    components = {
        "evidence_strength": round(evidence_strength, 2),
        "reported_limitation_support": round(limitation, 2) if limitation is not None else None,
        "corpus_coverage_gap": round(coverage, 2) if coverage is not None else None,
        "semantic_relevance": round(semantic, 2) if semantic is not None else None,
        "future_work_support": round(future, 2) if future is not None else None,
    }
    weights = {key: value for key, value in _WEIGHTS.items() if components[key] is not None}
    total_weight = sum(weights.values())
    score = sum(components[key] * weight for key, weight in weights.items()) / total_weight if total_weight else 0.0
    breakdown = {
        "components_0_to_100": components,
        "configured_weights": _WEIGHTS,
        "weights_used_renormalized_for_available_components": {key: round(value / total_weight, 4) for key, value in weights.items()} if total_weight else {},
        "score_formula": "weighted mean of available components; unavailable components are null and their configured weights are proportionally renormalized",
        "score_is_probability": False,
    }
    return round(score, 2), breakdown


def _make_title(category: str, row: dict) -> str:
    sentence = row["sentence"].strip().strip("\"'“”")
    prefix = {
        "methodological_gap": "Reported methodological limitation",
        "dataset_evaluation_gap": "Reported dataset or evaluation limitation",
        "technology_integration_opportunity": "Author-stated technology integration direction",
        "future_research_opportunity": "Author-stated future research direction",
        "unresolved_research_question": "Author-stated unresolved challenge",
        "corpus_coverage_observation": "Selected-corpus coverage observation",
    }[category]
    if len(sentence) > 126:
        sentence = sentence[:123].rsplit(" ", 1)[0].rstrip(" ,;:") + "..."
    title = f"{prefix}: {sentence}"
    # Do not emit unsupported novelty language even if a source excerpt contains it.
    return re.sub(r"\b(?:globally novel|never been researched|unprecedented discovery)\b", "potentially underexplored", title, flags=re.I)


def _counterevidence(candidate_rows: list[dict], chunks_by_doc: dict[str, list[SemanticChunk]], evidence: list[dict], evidence_seen: dict[tuple, str], doc_by_id: dict[str, Document], analyses: dict[str, NLPAnalysis] | None = None, *, section_cache: dict[str, list] | None = None, vector_cache: dict[str, np.ndarray | None] | None = None, timings: dict[str, float] | None = None) -> tuple[list[str], list[tuple[str, float]]]:
    started = time.perf_counter()
    seed_vectors = []
    source_keys = {(row["document_id"], row["chunk_id"]) for row in candidate_rows}
    terms = _token_set(" ".join(row["sentence"] for row in candidate_rows))
    for row in candidate_rows:
        try:
            seed_vectors.append(vector_from_blob(row["chunk"].embedding, row["chunk"].embedding_dimension))
        except ValueError:
            continue
    if not seed_vectors:
        return [], []
    seed = np.mean(np.stack(seed_vectors), axis=0)
    norm = float(np.linalg.norm(seed))
    if not norm:
        return [], []
    seed /= norm
    section_rows_by_document = section_cache or {
        identifier: _heading_sections(chunks, (analyses or {}).get(identifier))
        for identifier, chunks in chunks_by_doc.items()
    }
    retrieval_pool = []
    for identifier, chunks in chunks_by_doc.items():
        # Counterevidence must come from a different selected paper than the
        # primary claim; another passage in the same source is related context.
        if identifier in {row["document_id"] for row in candidate_rows}:
            continue
        section_rows = section_rows_by_document[identifier]
        allowed_ids = {chunk.chunk_id for chunk, spans in section_rows if any(section not in {"references", "bibliography", "acknowledgments"} for _, _, section in spans)}
        for chunk in chunks:
            if chunk.chunk_id in allowed_ids and (identifier, chunk.chunk_id) not in source_keys:
                retrieval_pool.append((chunk, doc_by_id[identifier].title))
    cached_vectors = vector_cache if vector_cache is not None else {}
    ranked = []
    for chunk, title in retrieval_pool:
        if chunk.chunk_id not in cached_vectors:
            try:
                cached_vectors[chunk.chunk_id] = vector_from_blob(chunk.embedding, chunk.embedding_dimension)
            except ValueError:
                cached_vectors[chunk.chunk_id] = None
        vector = cached_vectors[chunk.chunk_id]
        if vector is None or len(vector) != len(seed):
            continue
        score = float(np.dot(seed, vector))
        if np.isfinite(score) and score >= 0.42:
            ranked.append((score, chunk, title))
    ranked.sort(key=lambda item: (-item[0], item[1].document_id, item[1].chunk_index))
    ranked = ranked[:12]
    contextual, contradictory = [], []
    for score, chunk, title in ranked:
        identifier = chunk.document_id
        text = re.sub(r"\s+", " ", chunk.chunk_text).strip()
        if not text or _REFERENCE_ONLY_RE.search(text):
            continue
        shared_terms = terms & _token_set(text)
        overlap = len(shared_terms) / max(1, len(terms))
        if len(shared_terms) < 2 or overlap < 0.20:
            continue
        section_rows = next((spans for source_chunk, spans in section_rows_by_document[identifier] if source_chunk.chunk_id == chunk.chunk_id), [])
        sentence_match = next((match for match in _SENTENCE_RE.finditer(chunk.chunk_text) if _section_at(section_rows, match.start()) not in {"references", "bibliography", "acknowledgments"} and _COUNTER_SIGNAL_RE.search(match.group(0)) and len(_token_set(match.group(0)) & terms) >= 2), None)
        excerpt = _context_excerpt(chunk.chunk_text, sentence_match.start(), sentence_match.end()) if sentence_match else chunk.chunk_text[:850]
        row = {"document_id": identifier, "document_title": doc_by_id[identifier].title, "chunk_id": chunk.chunk_id, "page_start": chunk.page_start, "page_end": chunk.page_end, "sentence": sentence_match.group(0).strip() if sentence_match else chunk.chunk_text[:450], "excerpt": excerpt, "section": "retrieved_context", "evidence_type": "potential_counterevidence" if sentence_match else "related_context", "chunk": chunk}
        evidence_id = _new_evidence(row, evidence, evidence_seen)
        item = (evidence_id, score)
        if sentence_match:
            contradictory.append(item)
        elif len(contextual) < 2:
            contextual.append(item)
        if len(contradictory) >= 2 and len(contextual) >= 2:
            break
    if timings is not None:
        timings["counterevidence_retrieval_ms"] = timings.get("counterevidence_retrieval_ms", 0.0) + (time.perf_counter() - started) * 1000
    return [item[0] for item in contradictory], contextual


def _candidate_id(category: str, rows: list[dict], discriminator: str = "") -> str:
    signature = category + "|" + discriminator + "|" + "|".join(sorted(_normalize_sentence(row["sentence"]) for row in rows))
    return "gap-" + hashlib.sha256(signature.encode("utf-8")).hexdigest()[:12]


_COVERAGE_NOISE = {"acl", "corr", "google", "ieee", "acm", "springer", "elsevier", "copyright", "permission", "attribution", "license", "figure", "table", "author", "authors", "dataset", "data", "input", "output", "learning", "training", "system", "systems", "approach", "method", "methods", "study", "paper", "research", "results", "model", "models", "references", "doi", "arxiv"}
_COVERAGE_RESEARCH_TERMS = {"bert", "iot", "internet of things", "kubernetes", "blockchain", "zero trust", "transformer", "self-attention", "attention", "nfv", "devops", "edge computing", "cloud computing", "cloud orchestration", "container orchestration", "machine learning", "deep learning", "federated learning", "reinforcement learning", "explainable ai", "intrusion detection", "network security", "cybersecurity", "smart contract", "proof of work", "distributed ledger", "neural network", "natural language processing", "semantic search", "resource orchestration"}
_LICENSE_NOISE_RE = re.compile(r"\b(?:hereby grants permission|proper attribution|copyright|creative commons|license agreement|all rights reserved)\b", re.I)

def _excerpt_is_reference(chunks: list[SemanticChunk], chunk: SemanticChunk, excerpt: str, analysis: NLPAnalysis | None = None) -> bool:
    sections = dict((item.chunk_id, spans) for item, spans in _heading_sections(chunks, analysis))
    spans = sections.get(chunk.chunk_id, [])
    pattern = r"\s+".join(re.escape(part) for part in excerpt.split()[:30])
    match = re.search(pattern, chunk.chunk_text, re.I) if pattern else None
    if match and _section_at(spans, match.start()) in {"references", "bibliography", "acknowledgments"}:
        return True
    return bool(_REFERENCE_ONLY_RE.search(excerpt) or _LICENSE_NOISE_RE.search(excerpt))


def _compatible_corpus_concepts(context: dict, db: Session, ids: set[str], chunks_by_doc: dict[str, list[SemanticChunk]], analyses: dict[str, NLPAnalysis]) -> list[dict]:
    run_id = context.get("knowledge_run_id")
    if not run_id:
        return []
    run = db.get(KnowledgeRun, run_id)
    if not run or not run.result:
        return []
    result = []
    evidence_by_id = {item["evidence_id"]: item for item in run.result.get("evidence", []) if item.get("evidence_id")}
    people = {
        normalize_concept(entity.get("text") or entity.get("name") or "")
        for analysis in analyses.values()
        for entity in (analysis.entities or [])
        if str(entity.get("label", "")).casefold() in {"person", "per"}
    }
    normalized_chunks = {identifier: _heading_sections(chunks, analyses.get(identifier)) for identifier, chunks in chunks_by_doc.items()}
    for item in run.result.get("concepts", []):
        name = str(item.get("normalized_name") or "").strip()
        if not name or name in _COVERAGE_NOISE or name not in _COVERAGE_RESEARCH_TERMS or name in people:
            continue
        if any(person and (name == person or name in person.split()) for person in people):
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.I)
        supporting_doc_ids = set()
        for document_id, chunk_sections in normalized_chunks.items():
            for chunk, spans in chunk_sections:
                if any(pattern.search(chunk.chunk_text[start:end]) for start, end, section in spans if section not in {"references", "bibliography", "acknowledgments"}):
                    supporting_doc_ids.add(document_id)
                    break
        df = len(supporting_doc_ids)
        if df < 1 or df > 2:
            continue
        refs = [evidence_by_id.get(ref) for ref in item.get("evidence_ids", [])]
        refs = [ref for ref in refs if ref and ref.get("document_id") in supporting_doc_ids]
        selected_refs = []
        for ref in refs:
            excerpt = str(ref.get("excerpt") or "")
            document_id = ref.get("document_id")
            chunk = db.get(SemanticChunk, ref.get("chunk_id"))
            if not chunk or document_id not in ids or chunk.document_id != document_id:
                continue
            if len(excerpt) < 55 or _excerpt_is_reference(chunks_by_doc.get(document_id, []), chunk, excerpt, analyses.get(document_id)) or not pattern.search(excerpt):
                continue
            selected_refs.append(ref)
        if not selected_refs:
            continue
        result.append({"name": name, "document_frequency": df, "evidence": selected_refs[:2], "relevance_score": item.get("relevance_score")})
    return result


def _validate_result(result: dict, selected_ids: set[str], chunks_by_doc: dict[str, list[SemanticChunk]]) -> bool:
    chunks = {chunk.chunk_id: chunk for identifier in selected_ids for chunk in chunks_by_doc.get(identifier, [])}
    for item in result.get("evidence", []):
        chunk = chunks.get(item.get("chunk_id"))
        if not chunk or chunk.document_id != item.get("document_id") or chunk.page_start != item.get("page_start") or chunk.page_end != item.get("page_end"):
            return False
        if item.get("document_id") not in selected_ids or not item.get("excerpt") or re.sub(r"\s+", " ", item["excerpt"]).strip() not in re.sub(r"\s+", " ", chunk.chunk_text).strip():
            return False
    evidence_ids = {item["evidence_id"] for item in result.get("evidence", [])}
    for candidate in result.get("candidates", []):
        if not candidate.get("evidence_ids") or not set(candidate["evidence_ids"]).issubset(evidence_ids):
            return False
        if candidate["category"] == "technology_integration_opportunity" and len(candidate["related_document_ids"]) < 2:
            return False
        for comparison in candidate.get("comparison_context", []):
            if not comparison.get("label", "").startswith("Prior AI-generated comparison claim") or not set(comparison.get("evidence_ids", [])).issubset(evidence_ids):
                return False
    return True


def analyze_research_gaps(db: Session, documents: list[Document], analyses: dict[str, NLPAnalysis], indexes: dict[str, SemanticIndexJob], fingerprints: dict, *, categories: list[str] | None, maximum_candidates: int, minimum_evidence: int, include_llm_refinement: bool = False) -> dict:
    if include_llm_refinement:
        raise ResearchGapInputError("Optional local LLM refinement is not enabled; deterministic discovery remains available.")
    started = time.perf_counter()
    ids = [doc.id for doc in documents]
    selected_ids = set(ids)
    doc_by_id = {doc.id: doc for doc in documents}
    stage_started = time.perf_counter()
    chunks_by_doc = {}
    for document in documents:
        index = indexes[document.id]
        chunks_by_doc[document.id] = db.scalars(select(SemanticChunk).where(
            SemanticChunk.document_id == document.id,
            SemanticChunk.embedding_model == index.embedding_model,
            SemanticChunk.source_hash == index.source_hash,
            SemanticChunk.embedding_status == "indexed",
        ).order_by(SemanticChunk.chunk_index)).all()
    if any(not chunks_by_doc[identifier] for identifier in ids):
        raise ResearchGapInputError("Every selected paper needs at least one current indexed evidence passage")
    chunk_load_ms = (time.perf_counter() - stage_started) * 1000

    stage_started = time.perf_counter()
    compatible = _compatible_context(db, ids, fingerprints)
    lightweight, trend_context = _topic_and_concept_context(ids, [], analyses, compatible, db)
    context_ms = (time.perf_counter() - stage_started) * 1000
    stage_started = time.perf_counter()
    extracted = _extract_passage_candidates(documents, chunks_by_doc, analyses)
    passage_extraction_ms = (time.perf_counter() - stage_started) * 1000
    selected_categories = set(GapCategory.__args__ if categories is None else categories)
    evidence: list[dict] = []
    evidence_seen: dict[tuple, str] = {}
    candidates = []
    filtered_by_category: Counter = Counter()
    section_cache = {identifier: _heading_sections(chunks_by_doc[identifier], analyses.get(identifier)) for identifier in ids}
    vector_cache: dict[str, np.ndarray | None] = {}
    retrieval_timings: dict[str, float] = {}

    stage_started = time.perf_counter()
    for group in _candidate_groups(extracted):
        category = group[0]["category"]
        if category not in selected_categories:
            continue
        distinct_docs = {row["document_id"] for row in group}
        if len(group) < minimum_evidence:
            continue
        if category == "technology_integration_opportunity" and len(distinct_docs) < 2:
            continue
        direct_ids = [_new_evidence(row, evidence, evidence_seen) for row in group]
        related_concepts = _related_concepts(group, lightweight["terms_by_doc"], lightweight["concepts"])
        related_topics = _related_topics(group, trend_context["topics"])
        contradictory_ids, contextual = _counterevidence(group, chunks_by_doc, evidence, evidence_seen, doc_by_id, analyses, section_cache=section_cache, vector_cache=vector_cache, timings=retrieval_timings)
        comparison_context = []
        related_doc_ids = {row["document_id"] for row in group}
        for comparison in compatible.get("comparison_runs", []):
            for observation in comparison.get("observations", []):
                cited_rows = observation["evidence"]
                cited_ids = {row["document_id"] for row in cited_rows}
                if not (cited_ids & related_doc_ids) or observation.get("dimension") not in {"limitations", "future_work", "methodology", "evaluation", "datasets", "problem"}:
                    continue
                comparison_evidence_ids = [_new_evidence(row, evidence, evidence_seen) for row in cited_rows]
                comparison_context.append({"comparison_run_id": comparison["run_id"], "dimension": observation["dimension"],
                                           "relation": observation["relation"], "claim_kind": observation["claim_kind"],
                                           "statement": observation["statement"], "evidence_ids": comparison_evidence_ids,
                                           "label": "Prior AI-generated comparison claim; citation passages resolve to current source chunks, but the claim is secondary context and is not scored as primary evidence."})
                if len(comparison_context) >= 3:
                    break
            if len(comparison_context) >= 3:
                break
        # Retrieval similarity is related context, not support or entailment;
        # do not let it increase the candidate's heuristic priority score.
        priority, breakdown = _rank_score(group, category, related_concepts, len(documents), None)
        direct_kind = "author_stated" if all(row["evidence_type"].startswith("author_stated") for row in group) else "computationally_inferred"
        representative = group[0]
        sentence = representative["sentence"]
        description = (
            "Authors explicitly state: “" + sentence + "”"
            if direct_kind == "author_stated"
            else "This observation is inferred from selected-corpus counts and source passages; it is not a claim about the wider literature."
        )
        papers = []
        for identifier in sorted(distinct_docs, key=lambda value: (doc_by_id[value].title.casefold(), value)):
            papers.append({"document_id": identifier, "title": doc_by_id[identifier].title})
        id_to_row = {row["document_id"]: row for row in group}
        if category == "technology_integration_opportunity" and len(distinct_docs) < 2:
            continue
        candidate = {
            "candidate_id": _candidate_id(category, group),
            "title": _make_title(category, representative),
            "category": category,
            "description": description,
            "supporting_observations": [{"text": row["sentence"], "classification": row["evidence_type"], "document_id": row["document_id"], "section": row["section"]} for row in group],
            "related_papers": papers,
            "related_document_ids": sorted(distinct_docs),
            "related_concepts": related_concepts,
            "related_topics": related_topics,
            "evidence_ids": direct_ids,
            "contextual_evidence_ids": [item[0] for item in contextual],
            "potential_contradictory_evidence_ids": contradictory_ids,
            "counterevidence_scope": "Other selected papers only; a retrieved lexical counter-signal is a review prompt, not a verified contradiction." if contradictory_ids else "No potentially qualifying passage was retrieved from other selected papers; this is not a claim about the wider literature.",
            "comparison_context": comparison_context,
            "suggested_research_question": "What additional study would test or extend the limitation or direction stated in the cited passage?",
            "suggested_investigation_direction": "Plan a targeted follow-up study around the source-stated issue; choose methods, datasets, and evaluation criteria only after reviewing the full papers and related literature.",
            "suggestion_type": "system_generated_suggestion_not_source_finding",
            "priority_score": priority,
            "score_breakdown": breakdown,
            "limitations_and_uncertainty": [
                "This is a candidate derived from the selected documents, not a verified discovery or global novelty claim.",
                "Source-linked text establishes traceability, not semantic entailment; review each complete passage and paper.",
                "Semantic similarity is shown as related context and is excluded from priority scoring. Potential counterevidence requires multiple shared content terms plus a qualifying counter-signal and human review.",
            ],
            "evidence_scope": {"paper_count": len(distinct_docs), "selected_corpus_size": len(documents), "scope_note": "Selected document corpus only; no global literature search was performed."},
            "classification": direct_kind,
            "evidence_strength_note": "Evidence count and supporting-paper diversity are heuristic signals; the minimum evidence rule is applied separately from the score.",
        }
        if category == "technology_integration_opportunity" and len(distinct_docs) < 2:
            continue
        candidates.append(candidate)
        filtered_by_category[category] += 1

    # Corpus coverage observations reuse a compatible Stage 7.2 concept run.
    # If none matches scope and fingerprints, the engine reports this input as
    # unavailable rather than silently mixing results from another selection.
    if "corpus_coverage_observation" in selected_categories:
        for concept in _compatible_corpus_concepts(compatible, db, selected_ids, chunks_by_doc, analyses)[:3]:
            if len(candidates) >= maximum_candidates:
                break
            key = (concept["name"], concept["document_frequency"])
            if any(candidate.get("coverage_concept_key") == key for candidate in candidates):
                continue
            concept_rows = []
            for ref in concept["evidence"]:
                chunk = db.get(SemanticChunk, ref["chunk_id"])
                if not chunk or chunk.document_id not in selected_ids:
                    continue
                excerpt = ref.get("excerpt", "")
                if not excerpt or excerpt not in chunk.chunk_text:
                    continue
                concept_rows.append({"document_id": chunk.document_id, "document_title": doc_by_id[chunk.document_id].title, "chunk_id": chunk.chunk_id, "page_start": chunk.page_start, "page_end": chunk.page_end, "sentence": excerpt, "excerpt": excerpt, "section": "concept_passage", "category": "corpus_coverage_observation", "evidence_type": "computationally_inferred", "chunk": chunk})
            paper_ids = {row["document_id"] for row in concept_rows}
            if not concept_rows or len(concept_rows) < minimum_evidence:
                continue
            evidence_ids = [_new_evidence(row, evidence, evidence_seen) for row in concept_rows]
            citation_links = []
            # Match concept to existing trend topics only through shared supported papers.
            topic_refs = _related_topics(concept_rows, trend_context["topics"])
            coverage_score = max(0.0, 100 * (1 - concept["document_frequency"] / len(documents)))
            priority, breakdown = _rank_score(concept_rows, "corpus_coverage_observation", [{"document_frequency": concept["document_frequency"]}], len(documents), None)
            score_components = breakdown["components_0_to_100"]
            score_components["corpus_coverage_gap"] = round(coverage_score, 2)
            available = {key: value for key, value in _WEIGHTS.items() if score_components[key] is not None}
            denominator = sum(available.values())
            priority = round(sum(score_components[key] * weight for key, weight in available.items()) / denominator, 2)
            title = f"Limited representation of {concept['name']} in the selected corpus"
            if re.search(r"\b(?:globally novel|never been researched|unprecedented discovery)\b", title, re.I):
                continue
            candidates.append({
                "candidate_id": _candidate_id("corpus_coverage_observation", concept_rows, concept["name"]),
                "title": title,
                "category": "corpus_coverage_observation",
                "description": f"The compatible Stage 7.2 knowledge run found this concept in {concept['document_frequency']} of {len(documents)} selected papers. This is a corpus-coverage count only; it does not indicate that the wider research community has ignored the topic.",
                "supporting_observations": [{"text": f"Concept document frequency: {concept['document_frequency']} of {len(documents)} selected papers.", "classification": "computationally_inferred", "document_id": identifier, "section": "selected_corpus"} for identifier in sorted(paper_ids)],
                "related_papers": [{"document_id": identifier, "title": doc_by_id[identifier].title} for identifier in sorted(paper_ids)],
                "related_document_ids": sorted(paper_ids),
                "related_concepts": [{"name": concept["name"], "document_frequency": concept["document_frequency"], "relevance_score": concept.get("relevance_score"), "source": "compatible saved knowledge extraction"}],
                "related_topics": topic_refs,
                "evidence_ids": evidence_ids,
                "contextual_evidence_ids": [],
                "potential_contradictory_evidence_ids": [],
                "suggested_research_question": f"How is {concept['name']} represented across a broader, independently selected literature corpus?",
                "suggested_investigation_direction": "Expand the literature search using a documented search protocol before drawing a broader coverage conclusion.",
                "suggestion_type": "system_generated_suggestion_not_source_finding",
                "priority_score": priority,
                "score_breakdown": breakdown,
                "limitations_and_uncertainty": ["This observation only describes the selected corpus and is not a global research-gap or novelty claim.", "Document frequency depends on the extraction and normalization settings of the compatible saved knowledge run."],
                "evidence_scope": {"paper_count": len(paper_ids), "selected_corpus_size": len(documents), "scope_note": "Selected document corpus only; no global literature search was performed."},
                "classification": "computationally_inferred",
                "evidence_strength_note": "Evidence count and corpus frequency are heuristic signals; evidence requirements are enforced separately.",
                "coverage_concept_key": key,
            })

    # Keep a candidate evidence cap independent of ranking; broad corpora never
    # create unbounded stored results.
    ranked = sorted(candidates, key=lambda item: (-item["priority_score"], item["category"], item["candidate_id"]))[:maximum_candidates]
    filtered_by_category = Counter(item["category"] for item in ranked)
    candidate_processing_ms = (time.perf_counter() - stage_started) * 1000
    result = {
        "analysis_version": _ANALYSIS_VERSION,
        "papers_analyzed": len(documents),
        "document_ids": ids,
        "candidates": ranked,
        "candidate_count": len(ranked),
        "category_distribution": dict(filtered_by_category),
        "evidence": evidence[:_EVIDENCE_LIMIT],
        "evidence_validation": {"all_references_resolve_to_selected_current_chunks": False, "reference_count": len(evidence), "validation_errors": []},
        "summary": _ABSTENTION if not ranked else "Candidates are selected-corpus hypotheses for follow-up literature review; they do not establish global novelty.",
        "priority_method": {"name": "Transparent weighted heuristic", "weights": _WEIGHTS, "minimum_evidence_is_independent_of_score": True, "missing_component_policy": "Store unavailable components as null and renormalize the remaining configured weights; do not impute a value."},
        "prerequisite_runs": {
            "knowledge_run_id": compatible["knowledge_run_id"],
            "knowledge_concept_count": compatible["knowledge_concept_count"],
            "trend_run_id": compatible["trend_run_id"],
            "trend_topic_count": compatible["trend_topic_count"],
            "comparison_runs": [{key: value for key, value in item.items() if key != "observations"} for item in compatible["comparison_runs"]],
            "comparison_claims_are_secondary_context_only": True,
        },
        "llm_refinement": {"status": "not_implemented", "model_name": settings.ollama_model, "generation_time_ms": None, "message": "Deterministic extraction only. Local LLM refinement is optional and was not requested or called."},
        "duration_ms": round((time.perf_counter() - started) * 1000, 2),
        "extraction_method": "Section-aware lexical extraction from current stored page-aware semantic chunks; corpus-coverage candidates reuse only a current exact-scope Stage 7.2 run; semantic context is ranked from saved vectors without embedding regeneration.",
        "limitations": ["A selected corpus of ten papers cannot establish global research novelty.", "Lexical cues identify passages for review; they do not prove that a passage semantically establishes a gap.", "Semantic similarity retrieves related context but does not prove support or contradiction.", "Survey authors' summaries of other work remain author-stated observations, not independently verified primary-source results."],
    }
    stage_started = time.perf_counter()
    valid_evidence = _validate_result(result, selected_ids, chunks_by_doc)
    validation_ms = (time.perf_counter() - stage_started) * 1000
    result["evidence_validation"] = {"all_references_resolve_to_selected_current_chunks": valid_evidence, "reference_count": len(result["evidence"]), "validation_errors": [] if valid_evidence else ["A candidate reference failed selected corpus/chunk/page/excerpt validation"]}
    if not valid_evidence:
        raise ResearchGapInputError("Evidence validation failed; the run was not saved as completed")
    stage_started = time.perf_counter()
    serialized = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    serialization_ms = (time.perf_counter() - stage_started) * 1000
    result["serialized_json_bytes"] = len(serialized.encode("utf-8"))
    result["performance_timings_ms"] = {"nlp_v2_validation_and_fingerprinting": None, "current_chunk_load": round(chunk_load_ms, 2), "compatible_upstream_run_lookup": round(context_ms, 2), "passage_extraction": round(passage_extraction_ms, 2), "candidate_grouping_evidence_retrieval_and_ranking": round(candidate_processing_ms, 2), "counterevidence_retrieval": round(retrieval_timings.get("counterevidence_retrieval_ms", 0.0), 2), "evidence_validation": round(validation_ms, 2), "result_json_encoding_estimate": round(serialization_ms, 2), "total_analysis": result["duration_ms"]}
    return result


def fingerprints_are_current(db: Session, run: ResearchGapRun) -> bool:
    try:
        _, _, _, current = _inputs(db, run.document_ids)
        return current == run.source_fingerprints
    except (ResearchGapInputError, TypeError, ValidationError):
        return False


def run_research_gap_analysis(run_id: str, session_factory) -> None:
    db = session_factory()
    try:
        run = db.get(ResearchGapRun, run_id)
        if run is None:
            return
        run.status = "processing"
        run.started_at = utc_now()
        db.commit()
        documents, analyses, indexes, fingerprints = _inputs(db, run.document_ids)
        if fingerprints != run.source_fingerprints:
            raise ResearchGapInputError("Selected paper data changed after discovery was queued")
        result = analyze_research_gaps(db, documents, analyses, indexes, fingerprints, **run.options)
        run.result = result
        run.status = "completed" if result["candidate_count"] else "completed_with_warnings"
        run.error_message = None
        run.completed_at = utc_now()
        db.commit()
    except Exception as exc:
        logger.exception("Research-gap run %s failed (%s)", run_id, type(exc).__name__)
        db.rollback()
        run = db.get(ResearchGapRun, run_id)
        if run:
            run.status = "failed"
            run.error_message = str(exc) if isinstance(exc, ResearchGapInputError) else "Research-gap candidate discovery could not complete. Confirm selected papers still have current NLP and semantic indexes, then retry."
            run.completed_at = utc_now()
            db.commit()
    finally:
        release_run(run_id)
        db.close()


def serialize_run(run: ResearchGapRun, *, include_result: bool = True, is_stale: bool = False) -> dict:
    output = {
        "run_id": run.id,
        "status": run.status,
        "document_ids": run.document_ids,
        "papers_analyzed": len(run.document_ids),
        "options": run.options,
        "created_at": run.created_at.isoformat(),
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "completed_at": run.completed_at.isoformat() if run.completed_at else None,
        "error_message": run.error_message,
        "is_stale": bool(is_stale),
    }
    if include_result:
        output["result"] = run.result
    elif run.result:
        output["summary"] = {key: run.result.get(key) for key in ("candidate_count", "category_distribution", "duration_ms")}
    return output
