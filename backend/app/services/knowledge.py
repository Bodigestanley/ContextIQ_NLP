from __future__ import annotations

import json
import hashlib
import logging
import math
import re
import threading
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.document import Document, utc_now
from app.models.knowledge import KnowledgeRun
from app.models.nlp_analysis import NLPAnalysis
from app.models.semantic import SemanticChunk, SemanticIndexJob
from app.services.comparison import document_readiness
from app.services.freshness import document_metadata_hash, nlp_outputs_hash, semantic_index_revision
from app.services.nlp.spacy_support import load_spacy_model
from app.services.nlp.stop_words import get_english_stop_words
from app.services.ollama import OllamaGenerationFailed, OllamaInvalidResponse, OllamaModelMissing, OllamaTimeout, OllamaUnavailable, generate
from app.services.semantic.embeddings import model_version
from app.services.semantic.indexing import source_hash

logger = logging.getLogger("contextiq.knowledge")
KNOWLEDGE_NLP_VERSION = "nlp-v2"
KNOWLEDGE_ALGORITHM_VERSION = "11.5.3"
_TOKEN_RE = re.compile(r"[\w]+(?:[-’'][\w]+)*", re.UNICODE)
_SENTENCE_RE = re.compile(r"[^.!?\n]+(?:[.!?]+|$)")
_FINDING_CUE_RE = re.compile(
    r"\b(?:results?\s+(?:show|indicate|demonstrate|suggest)|we\s+(?:find|found|show|demonstrate|observe|achieve)|"
    r"our\s+(?:results|experiments|evaluation)\s+(?:show|indicate|demonstrate)|"
    r"(?:outperform|improv\w*|reduc\w*|increase\w*|decreas\w*|achiev\w*|significant(?:ly)?)\b)",
    re.IGNORECASE,
)
_METHOD_SECTION_RE = re.compile(
    r"(?im)^\s*(?:\d+(?:\.\d+)*\s+)?(?:method(?:ology)?|materials\s+and\s+methods|experimental\s+setup|experiments?|implementation|evaluation|proposed\s+approach)\s*[:.]?\s*$"
)
_AUTHOR_ACTION_RE = re.compile(
    r"\b(?:we|our\s+(?:work|study|approach)|this\s+(?:paper|study|work))\b.{0,120}\b(?:use|used|using|employ\w*|appl\w*|implement\w*|propos\w*|evaluat\w*|introduc\w*|develop\w*|train\w*|measure\w*)\b",
    re.IGNORECASE,
)
_NUMBER_UNIT_RE = re.compile(r"(?<![\w.])\d+(?:[,.]\d+)*(?:\s?(?:%|percent|ms|s|sec|seconds?|minutes?|hours?|kb|mb|gb|tb|\w+/s))?", re.IGNORECASE)
_NOISE_TERMS = {
    "al", "et", "author", "authors", "fig", "figure", "figures", "table", "tables", "paper", "papers",
    "study", "studies", "journal", "doi", "https", "http", "arxiv", "preprint", "pp", "vol", "issue",
    "using", "used", "use", "based", "proposed", "shown", "show", "result", "results", "section",
    "introduction", "conclusion", "conclusions", "abstract", "references", "keywords", "copyright",
    "data", "systems", "system", "applications", "application", "research", "model", "models",
    "analysis", "challenge", "challenges", "also", "layer", "layers", "resource", "resources",
    "task", "tasks", "sentence", "sentences", "representation", "representations", "input", "inputs", "output", "outputs",
    "org",
}
_BOILERPLATE_MARKERS = {
    "ieee", "acm", "springer", "elsevier", "creativecommons", "creative", "commons", "attribution",
    "institutional", "affiliations", "affiliation", "credit", "license", "licenses", "competing", "interests",
}
_GENERIC_PHRASES = {
    "this paper", "this study", "the authors", "the proposed", "the results", "the data", "the paper", "the study",
    "no competing interests", "institutional affiliations", "creative commons", "a creative commons attribution",
    "international conference", "the copyright holder", "future directions", "future direction",
    "best model", "different task", "the development set", "human and machine translation",
}


class LLMFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statement: str = Field(min_length=1, max_length=500)
    scope: Literal["paper_specific", "cross_paper"]
    evidence_ids: list[str] = Field(min_length=1, max_length=5)


class LLMFindingsOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    findings: list[LLMFinding] = Field(default_factory=list, max_length=8)
    insufficient_evidence: bool = False


class KnowledgeLLMValidationError(ValueError):
    """Safe validation category that retains timing without retaining model text."""

    def __init__(self, category: str, generation_time_ms: float):
        self.category = category
        self.generation_time_ms = round(generation_time_ms, 2)
        super().__init__(category)


def normalize_concept(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value or "")).replace("\u00ad", "")
    value = re.sub(r"[-‐‑‒–—]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip(" \t\r\n.,;:!?()[]{}<>\"'`")
    words = value.casefold().split()
    normalized = []
    for word in words:
        if len(word) < 5 or word in {"series", "species"} or word.endswith(("ss", "us", "is", "ics", "sis")):
            normalized.append(word)
        elif word.endswith("ies") and word not in {"series", "species"}:
            normalized.append(word[:-3] + "y")
        elif word.endswith("tes"):
            # Many technical proper names end in -tes (for example Kubernetes);
            # stripping only the final s would create a false canonical label.
            normalized.append(word)
        elif word.endswith("s"):
            normalized.append(word[:-1])
        else:
            normalized.append(word)
    return " ".join(normalized)


def _tokens(value: str) -> list[str]:
    return [normalize_concept(match.group(0)) for match in _TOKEN_RE.finditer(value)]


def _reference_page_ranges(analysis: NLPAnalysis) -> list[tuple[int, int]]:
    ranges = []
    for section in analysis.sections or []:
        name = str(section.get("name", ""))
        if not re.search(r"reference|bibliograph", name, re.IGNORECASE):
            continue
        try:
            start = int(section["page_start"])
            end = int(section.get("page_end") or start)
        except (KeyError, TypeError, ValueError):
            continue
        if start > 0 and end >= start:
            ranges.append((start, end))
    return ranges


def _chunk_overlaps_ranges(chunk: SemanticChunk, ranges: list[tuple[int, int]]) -> bool:
    if chunk.page_start is None:
        return False
    chunk_end = chunk.page_end or chunk.page_start
    return any(chunk.page_start <= end and chunk_end >= start for start, end in ranges)


def _unique_indexed_sentence_text(chunks: list[SemanticChunk]) -> str:
    sentences = []
    seen = set()
    for chunk in chunks:
        for match in _SENTENCE_RE.finditer(chunk.chunk_text):
            sentence = match.group(0).strip()
            key = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", sentence)).casefold()
            if key and key not in seen:
                seen.add(key)
                sentences.append(sentence)
    return "\n".join(sentences)


def _valid_candidate(value: str, stop_words: set[str]) -> bool:
    normalized = normalize_concept(value)
    if not normalized or len(normalized) > 100 or normalized in _GENERIC_PHRASES:
        return False
    if re.search(r"(?:https?://|www\.|doi\s*:)", normalized, re.IGNORECASE):
        return False
    parts = _tokens(normalized)
    if not parts or len(parts) > 5 or any(len(part) > 40 for part in parts):
        return False
    if len(parts) > 1 and any(part.isdigit() for part in parts):
        return False
    if any(part in _BOILERPLATE_MARKERS for part in parts):
        return False
    if len(parts) == 1:
        return len(parts[0]) >= 3 and any(char.isalpha() for char in parts[0]) and parts[0] not in stop_words and parts[0] not in _NOISE_TERMS and not parts[0].isdigit()
    content = [part for part in parts if part not in stop_words]
    return len(content) >= 2 and not all(part in _NOISE_TERMS for part in content)


def _source_fingerprint(document: Document, analysis: NLPAnalysis, index: SemanticIndexJob) -> dict:
    return {
        "text_hash": source_hash(document.extracted_text or ""),
        "document_title_hash": document_metadata_hash(document, fields=("title",)),
        "nlp_analysis_id": analysis.id,
        "nlp_version": analysis.processing_version,
        "nlp_output_hash": nlp_outputs_hash(analysis, fields=("keywords", "entities", "tfidf", "technical_concepts", "sections", "abstract_analysis", "extracted_metadata", "statistics")),
        "embedding_model": index.embedding_model,
        "semantic_source_hash": index.source_hash,
        "semantic_index_revision": semantic_index_revision(index),
        "knowledge_algorithm_version": KNOWLEDGE_ALGORITHM_VERSION,
    }


def knowledge_document_readiness(db: Session, document: Document):
    """Knowledge extraction requires the newest valid NLP v2 result when present."""
    ready, reason, analysis, index = document_readiness(db, document)
    if not ready:
        return ready, reason, analysis, index
    latest_v2 = db.scalar(select(NLPAnalysis).where(
        NLPAnalysis.document_id == document.id,
        NLPAnalysis.processing_version == KNOWLEDGE_NLP_VERSION,
        NLPAnalysis.status.in_(["completed", "completed_with_warnings"]),
    ).order_by(NLPAnalysis.processed_at.desc()))
    if latest_v2 is None:
        return False, "A completed NLP v2 analysis is required for Knowledge Discovery", analysis, index
    return True, None, latest_v2, index


def _build_candidate_sets(documents: list[Document], analyses: dict[str, NLPAnalysis], chunks_by_doc: dict[str, list[SemanticChunk]], stop_words: set[str]):
    candidates: dict[str, dict[str, set[str]]] = {doc.id: defaultdict(set) for doc in documents}
    surfaces: dict[str, set[str]] = defaultdict(set)
    entity_rows: dict[tuple[str, str], dict] = {}
    entity_doc_counts: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)

    for doc in documents:
        analysis = analyses[doc.id]
        person_names = {normalize_concept(str(row.get("text", ""))) for row in analysis.entities or [] if str(row.get("label", "")).upper() == "PERSON"}
        for row in analysis.keywords or []:
            surface = str(row.get("term", "")).strip()
            normalized = normalize_concept(surface)
            if _valid_candidate(surface, stop_words) and normalized not in person_names:
                candidates[doc.id][normalized].add("saved_keyword")
                surfaces[normalized].add(surface)
        for row in ((analysis.tfidf or {}).get("terms") or []):
            surface = str(row.get("term", "")).strip()
            normalized = normalize_concept(surface)
            if _valid_candidate(surface, stop_words) and normalized not in person_names:
                candidates[doc.id][normalized].add("saved_tfidf")
                surfaces[normalized].add(surface)
        for row in analysis.technical_concepts or []:
            surface = str(row.get("text", "")).strip()
            normalized = normalize_concept(surface)
            if _valid_candidate(surface, stop_words) and normalized not in person_names:
                candidates[doc.id][normalized].add("nlp_v2_technical_concept")
                surfaces[normalized].add(surface)
        metadata = analysis.extracted_metadata or {}
        for value in metadata.get("author_keywords", []) or []:
            surface = str(value).strip()
            normalized = normalize_concept(surface)
            if _valid_candidate(surface, stop_words) and normalized not in person_names:
                candidates[doc.id][normalized].add("nlp_v2_author_keyword")
                surfaces[normalized].add(surface)
        for row in analysis.entities or []:
            surface = str(row.get("text", "")).strip()
            label = str(row.get("label", "UNKNOWN")).upper()[:30]
            normalized = normalize_concept(surface)
            if not _valid_candidate(surface, stop_words):
                continue
            # Keep people visible in the entity explorer, but avoid treating author names as research concepts.
            # Keep named entities in their own explorer. General NER labels are not
            # promoted to the concept ranking, even when the label looks technical.
            key = (normalized, label)
            entity = entity_rows.setdefault(key, {"normalized_name": normalized, "name": surface, "label": label, "surface_forms": set(), "occurrences": 0})
            entity["surface_forms"].add(surface)
            entity["occurrences"] += max(0, int(row.get("count", 0) or 0))
            entity_doc_counts[key][doc.id] = max(entity_doc_counts[key].get(doc.id, 0), max(0, int(row.get("count", 0) or 0)))

    nlp, spacy_error = load_spacy_model()
    noun_phrase_count = 0
    if nlp is not None:
        for doc in documents:
            rows = chunks_by_doc[doc.id]
            try:
                for chunk, parsed in zip(rows, nlp.pipe((item.chunk_text for item in rows), batch_size=64), strict=True):
                    for noun_phrase in parsed.noun_chunks:
                        surface = noun_phrase.text.strip()
                        normalized = normalize_concept(surface)
                        if _valid_candidate(surface, stop_words) and len(_tokens(surface)) >= 2 and normalized not in person_names:
                            candidates[doc.id][normalized].add("noun_phrase")
                            surfaces[normalized].add(surface)
                            noun_phrase_count += 1
            except (ValueError, RuntimeError, TypeError) as exc:
                logger.warning("Noun phrase extraction was unavailable (%s)", type(exc).__name__)
                spacy_error = "Local spaCy noun-phrase extraction did not complete; saved NLP terms and entities were used."
                break

    return candidates, surfaces, entity_rows, entity_doc_counts, noun_phrase_count, spacy_error


def _count_candidate_occurrences(text: str, candidate_set: set[str], stop_words: set[str]) -> Counter:
    if not candidate_set or not text:
        return Counter()
    token_candidates = {tuple(_tokens(candidate)): candidate for candidate in candidate_set}
    max_length = min(5, max(map(len, token_candidates)))
    occurrences: Counter = Counter()
    for sentence_match in _SENTENCE_RE.finditer(text):
        words = _tokens(sentence_match.group(0))
        for start in range(len(words)):
            for length in range(1, min(max_length, len(words) - start) + 1):
                parts = words[start:start + length]
                candidate = token_candidates.get(tuple(parts))
                if candidate and _valid_candidate(candidate, stop_words):
                    occurrences[candidate] += 1
    return occurrences


def _term_pattern(term: str) -> re.Pattern:
    tokens = normalize_concept(term).split()
    forms = []
    for token in tokens:
        escaped = re.escape(token)
        plural = re.escape(token[:-1] + "ies") if token.endswith("y") and len(token) > 3 else re.escape(token + "s")
        forms.append(rf"(?:{escaped}|{plural})")
    escaped = r"\s+".join(forms)
    return re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)


def _sentence_excerpt(text: str, start: int, end: int, max_chars: int = 600) -> str:
    left = max(text.rfind(".", 0, start), text.rfind("?", 0, start), text.rfind("!", 0, start), text.rfind("\n", 0, start)) + 1
    boundaries = [value for value in (text.find(".", end), text.find("?", end), text.find("!", end), text.find("\n", end)) if value >= 0]
    right = min(boundaries) + 1 if boundaries else len(text)
    excerpt = re.sub(r"\s+", " ", text[left:right]).strip()
    if len(excerpt) > max_chars:
        start_at = max(0, start - left - max_chars // 3)
        excerpt = excerpt[start_at:start_at + max_chars].strip()
    return excerpt


def _evidence_for_term(term: str, document_ids: list[str], chunks_by_doc: dict[str, list[SemanticChunk]], documents_by_id: dict[str, Document], evidence_store: dict[tuple, dict], evidence_order: list[str], *, max_documents: int = 3) -> list[str]:
    pattern = _term_pattern(term)
    refs = []
    for document_id in document_ids:
        for chunk in chunks_by_doc.get(document_id, []):
            match = pattern.search(chunk.chunk_text)
            if not match:
                continue
            excerpt = _sentence_excerpt(chunk.chunk_text, match.start(), match.end())
            if not excerpt:
                continue
            key = (document_id, chunk.chunk_id, chunk.page_start, chunk.page_end, excerpt)
            if key not in evidence_store:
                evidence_id = f"K{len(evidence_order) + 1}"
                evidence_order.append(evidence_id)
                evidence_store[key] = {
                    "evidence_id": evidence_id,
                    "document_id": document_id,
                    "document_title": documents_by_id[document_id].title,
                    "chunk_id": chunk.chunk_id,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "excerpt": excerpt,
                }
            refs.append(evidence_store[key]["evidence_id"])
            break
        if len(refs) >= max_documents:
            break
    return refs


def _extract_findings(chunks_by_doc: dict[str, list[SemanticChunk]], documents_by_id: dict[str, Document], evidence_store: dict[tuple, dict], evidence_order: list[str], per_document_limit: int = 5) -> list[dict]:
    findings = []
    for document_id, chunks in chunks_by_doc.items():
        doc_findings = set()
        for chunk in chunks:
            for sentence_match in _SENTENCE_RE.finditer(chunk.chunk_text):
                sentence = re.sub(r"\s+", " ", sentence_match.group(0)).strip()
                if len(sentence) < 50 or not _FINDING_CUE_RE.search(sentence):
                    continue
                normalized_sentence = normalize_concept(sentence)
                if normalized_sentence in doc_findings:
                    continue
                start = sentence_match.start()
                end = sentence_match.end()
                key = (document_id, chunk.chunk_id, chunk.page_start, chunk.page_end, sentence[:600])
                if key not in evidence_store:
                    evidence_id = f"K{len(evidence_order) + 1}"
                    evidence_order.append(evidence_id)
                    evidence_store[key] = {"evidence_id": evidence_id, "document_id": document_id, "document_title": documents_by_id[document_id].title, "chunk_id": chunk.chunk_id, "page_start": chunk.page_start, "page_end": chunk.page_end, "excerpt": sentence[:600]}
                doc_findings.add(normalized_sentence)
                findings.append({"document_id": document_id, "document_title": documents_by_id[document_id].title, "text": sentence[:600], "extraction_type": "rule_matched_reported_finding_candidate", "evidence_ids": [evidence_store[key]["evidence_id"]]})
                if len(doc_findings) >= per_document_limit:
                    break
            if len(doc_findings) >= per_document_limit:
                break
    return findings


def _cooccurrence_edges(concepts: list[dict], documents: list[Document], chunks_by_doc: dict[str, list[SemanticChunk]], evidence_store: dict[tuple, dict], evidence_order: list[str]) -> list[dict]:
    normalized_to_concept = {item["normalized_name"]: item for item in concepts}
    phrase_lookup = {}
    for item in concepts:
        name = normalize_concept(item["normalized_name"])
        phrase_lookup[tuple(name.split())] = name
        for surface in item["surface_forms"]:
            phrase_lookup[tuple(normalize_concept(surface).split())] = name
    max_phrase = max((len(phrase) for phrase in phrase_lookup), default=0)
    if not phrase_lookup:
        return []
    scores = {item["normalized_name"]: item["relevance_score"] for item in concepts}
    pairs: dict[tuple[str, str], dict] = {}
    for document in documents:
        for chunk in chunks_by_doc[document.id]:
            for sentence_index, sentence_match in enumerate(_SENTENCE_RE.finditer(chunk.chunk_text)):
                sentence = sentence_match.group(0).strip()
                words = _tokens(sentence)
                found = []
                for start in range(len(words)):
                    for length in range(1, min(max_phrase, len(words) - start) + 1):
                        normalized = phrase_lookup.get(tuple(words[start:start + length]))
                        if normalized in normalized_to_concept and normalized not in found:
                            found.append(normalized)
                if len(found) < 2:
                    continue
                found = sorted(found, key=lambda value: scores.get(value, 0), reverse=True)[:8]
                evidence_key = (document.id, chunk.chunk_id, chunk.page_start, chunk.page_end, re.sub(r"\s+", " ", sentence)[:600])
                if evidence_key not in evidence_store:
                    evidence_id = f"K{len(evidence_order) + 1}"
                    evidence_order.append(evidence_id)
                    evidence_store[evidence_key] = {"evidence_id": evidence_id, "document_id": document.id, "document_title": document.title, "chunk_id": chunk.chunk_id, "page_start": chunk.page_start, "page_end": chunk.page_end, "excerpt": evidence_key[-1]}
                evidence_id = evidence_store[evidence_key]["evidence_id"]
                for index, source in enumerate(found):
                    for target in found[index + 1:]:
                        pair = tuple(sorted((source, target)))
                        entry = pairs.setdefault(pair, {"documents": set(), "sentences": set(), "evidence_ids": []})
                        entry["documents"].add(document.id)
                        entry["sentences"].add((document.id, chunk.chunk_id, sentence_index))
                        if len(entry["evidence_ids"]) < 3 and evidence_id not in entry["evidence_ids"]:
                            entry["evidence_ids"].append(evidence_id)
    edges = []
    for (source, target), values in pairs.items():
        weight = len(values["sentences"])
        if weight < max(1, settings.knowledge_min_cooccurrence):
            continue
        edges.append({"source": f"concept:{source}", "target": f"concept:{target}", "relationship_type": "co_occurs_with", "weight": weight, "document_ids": sorted(values["documents"]), "evidence_ids": values["evidence_ids"], "explanation": "The normalized terms occur in the same extracted sentence; this is co-occurrence, not causation."})
    return edges


def validate_knowledge_evidence(result: dict, documents: list[Document], chunks_by_doc: dict[str, list[SemanticChunk]]) -> None:
    selected_ids = {document.id for document in documents}
    chunks = {(document_id, chunk.chunk_id): chunk for document_id, rows in chunks_by_doc.items() for chunk in rows}
    evidence = {item["evidence_id"]: item for item in result.get("evidence", [])}
    for item in evidence.values():
        chunk = chunks.get((item.get("document_id"), item.get("chunk_id")))
        if item.get("document_id") not in selected_ids or chunk is None:
            raise ValueError("Knowledge evidence points outside selected indexed passages")
        normalize = lambda value: re.sub(r"\s+", " ", str(value or "")).strip()
        if normalize(item.get("excerpt")) not in normalize(chunk.chunk_text):
            raise ValueError("Knowledge evidence excerpt is not present in its indexed passage")
        if item.get("page_start") != chunk.page_start or item.get("page_end") != chunk.page_end:
            raise ValueError("Knowledge evidence page range does not match its indexed passage")
    for concept in result.get("concepts", []):
        if any(identifier not in evidence for identifier in concept.get("evidence_ids", [])):
            raise ValueError("Knowledge concept has a missing evidence reference")
        if not any(_term_pattern(surface).search(evidence[identifier]["excerpt"]) for surface in concept.get("surface_forms", []) for identifier in concept.get("evidence_ids", []) if identifier in evidence):
            raise ValueError("Knowledge concept evidence does not contain an observed surface form")
    for edge in result.get("graph", {}).get("edges", []):
        if any(identifier not in evidence for identifier in edge.get("evidence_ids", [])):
            raise ValueError("Knowledge relationship has a missing evidence reference")
        if any(evidence[identifier]["document_id"] not in edge.get("document_ids", []) for identifier in edge.get("evidence_ids", []) if identifier in evidence):
            raise ValueError("Knowledge relationship evidence is outside its associated documents")


def extract_core_knowledge(db: Session, documents: list[Document], analyses: dict[str, NLPAnalysis], indexes: dict[str, SemanticIndexJob], *, minimum_document_frequency: int, maximum_concepts: int) -> dict:
    started = datetime.now().astimezone()
    stop_words, stop_source, _ = get_english_stop_words()
    doc_ids = [doc.id for doc in documents]
    documents_by_id = {doc.id: doc for doc in documents}
    chunks_by_doc: dict[str, list[SemanticChunk]] = {}
    reference_pages_by_doc: dict[str, list[int]] = {}
    reference_chunks_excluded = 0
    for doc in documents:
        index = indexes[doc.id]
        chunks = db.scalars(select(SemanticChunk).where(
            SemanticChunk.document_id == doc.id,
            SemanticChunk.embedding_model == index.embedding_model,
            SemanticChunk.source_hash == index.source_hash,
            SemanticChunk.embedding_status == "indexed",
        ).order_by(SemanticChunk.chunk_index)).all()
        reference_ranges = _reference_page_ranges(analyses[doc.id])
        reference_pages_by_doc[doc.id] = sorted({page for start, end in reference_ranges for page in range(start, end + 1)})
        chunks_by_doc[doc.id] = [chunk for chunk in chunks if not _chunk_overlaps_ranges(chunk, reference_ranges)]
        reference_chunks_excluded += len(chunks) - len(chunks_by_doc[doc.id])

    candidates, surfaces, entity_rows, entity_doc_counts, noun_phrase_count, spacy_error = _build_candidate_sets(documents, analyses, chunks_by_doc, stop_words)
    candidate_names = {name for rows in candidates.values() for name in rows}
    counts_by_doc: dict[str, Counter] = {}
    for doc in documents:
        counts_by_doc[doc.id] = _count_candidate_occurrences(_unique_indexed_sentence_text(chunks_by_doc[doc.id]), candidate_names, stop_words)

    totals: Counter = Counter()
    doc_frequency: dict[str, set[str]] = defaultdict(set)
    source_types: dict[str, set[str]] = defaultdict(set)
    for doc in documents:
        for normalized, sources in candidates[doc.id].items():
            count = counts_by_doc[doc.id].get(normalized, 0)
            if count <= 0:
                continue
            totals[normalized] += count
            doc_frequency[normalized].add(doc.id)
            source_types[normalized].update(sources)

    eligible_names = [name for name in totals if len(doc_frequency[name]) >= minimum_document_frequency]
    max_occurrences = max((totals[name] for name in eligible_names), default=1)
    ranked = []
    for name in eligible_names:
        df_ratio = len(doc_frequency[name]) / len(documents)
        occurrence_ratio = totals[name] / max_occurrences
        signals = source_types[name]
        technical_boost = 0.08 if signals.intersection({"nlp_v2_technical_concept", "nlp_v2_author_keyword"}) else 0.0
        phrase_boost = 0.025 if len(_tokens(name)) > 1 else 0.0
        relevance = round(min(1.0, (0.65 * df_ratio) + (0.35 * occurrence_ratio) + technical_boost + phrase_boost), 6)
        ranked.append((relevance, totals[name], name))
    ranked.sort(key=lambda row: (-row[0], -row[1], row[2]))
    selected_names = set()
    covered_documents = set()
    for _, _, name in ranked:
        if len(doc_frequency[name]) != 1:
            continue
        document_id = next(iter(doc_frequency[name]))
        if document_id not in covered_documents:
            selected_names.add(name)
            covered_documents.add(document_id)
            if len(selected_names) >= maximum_concepts:
                break
    for _, _, name in ranked:
        if len(selected_names) >= maximum_concepts:
            break
        selected_names.add(name)
    selected_ranked = [row for row in ranked if row[2] in selected_names]

    evidence_store: dict[tuple, dict] = {}
    evidence_order: list[str] = []
    concepts = []
    for relevance, occurrence_count, name in selected_ranked:
        supporting_ids = sorted(doc_frequency[name], key=lambda identifier: (documents_by_id[identifier].title.casefold(), identifier))
        evidence_ids = _evidence_for_term(name, supporting_ids, chunks_by_doc, documents_by_id, evidence_store, evidence_order, max_documents=len(supporting_ids))
        if not evidence_ids:
            continue
        concepts.append({
            "id": f"concept:{name}",
            "normalized_name": name,
            "concept_type": "technical_concept" if "nlp_v2_technical_concept" in source_types[name] else "author_keyword" if "nlp_v2_author_keyword" in source_types[name] else "keyword_or_phrase",
            "surface_forms": sorted(surfaces[name], key=lambda item: (item.casefold(), item))[:20],
            "document_frequency": len(doc_frequency[name]),
            "total_occurrences": occurrence_count,
            "document_ids": supporting_ids,
            "source_types": sorted(source_types[name]),
            "relevance_score": relevance,
            "score_method": "0.65 × distinct-paper document frequency ratio + 0.35 × run-relative occurrence ratio, with small NLP v2 technical-concept and phrase-quality boosts; prioritization only",
            "evidence_ids": evidence_ids,
        })

    shared = [item for item in concepts if item["document_frequency"] > 1]
    unique = [item for item in concepts if item["document_frequency"] == 1]

    entities = []
    distinct_entities = 0
    for (normalized, label), value in entity_rows.items():
        associated = sorted(entity_doc_counts[(normalized, label)])
        if not associated:
            continue
        distinct_entities += 1
        evidence_ids = _evidence_for_term(value["name"], associated, chunks_by_doc, documents_by_id, evidence_store, evidence_order, max_documents=len(associated))
        if not evidence_ids:
            continue
        entities.append({
            "normalized_name": normalized,
            "name": sorted(value["surface_forms"], key=lambda item: (item.casefold(), item))[0],
            "surface_forms": sorted(value["surface_forms"], key=lambda item: (item.casefold(), item))[:12],
            "label": label,
            "document_frequency": len(associated),
            "total_occurrences": value["occurrences"],
            "document_ids": associated,
            "evidence_ids": evidence_ids,
        })
    entities.sort(key=lambda item: (-item["document_frequency"], -item["total_occurrences"], item["normalized_name"], item["label"]))
    max_entities_returned = 400
    entities_truncated = len(entities) > max_entities_returned
    entities = entities[:max_entities_returned]

    methodology_mentions = []
    method_section_name = re.compile(r"method|experiment|evaluation|implementation|proposed.?approach|materials", re.IGNORECASE)
    for concept in concepts:
        for evidence_id in concept["evidence_ids"]:
            evidence = next((item for item in evidence_store.values() if item["evidence_id"] == evidence_id), None)
            if not evidence:
                continue
            excerpt = evidence["excerpt"]
            document_sections = analyses[evidence["document_id"]].sections or []
            section_names = sorted({
                str(row.get("name", "")).strip() for row in document_sections
                if method_section_name.search(str(row.get("name", "")))
                and row.get("page_start") is not None
                and evidence.get("page_start") is not None
                and int(row.get("page_start")) <= int(evidence["page_end"] or evidence["page_start"])
                and int(row.get("page_end") or row.get("page_start")) >= int(evidence["page_start"])
            })
            excerpt_heading = bool(_METHOD_SECTION_RE.search(excerpt))
            author_action = bool(_AUTHOR_ACTION_RE.search(excerpt))
            if section_names or excerpt_heading or author_action:
                methodology_mentions.append({
                    "concept_id": concept["id"],
                    "concept": concept["normalized_name"],
                    "document_id": evidence["document_id"],
                    "classification": "stored_section_page_overlap_candidate" if section_names else "excerpt_heading_mention" if excerpt_heading else "author_action_cue_candidate",
                    "section_names": section_names,
                    "usage_claim": False,
                    "evidence_ids": [evidence_id],
                })

    finding_candidates = _extract_findings(chunks_by_doc, documents_by_id, evidence_store, evidence_order)
    cooccurrence = _cooccurrence_edges(concepts, documents, chunks_by_doc, evidence_store, evidence_order)

    nodes = []
    for doc in documents:
        nodes.append({"id": f"document:{doc.id}", "node_type": "document", "label": doc.title, "document_id": doc.id, "category": doc.category, "document_frequency": 1})
    nodes.append({"id": "corpus:selected", "node_type": "corpus", "label": "Selected corpus", "document_frequency": len(documents)})
    available_concepts = max(0, settings.knowledge_max_nodes - len(nodes))
    concepts_for_graph = concepts[:available_concepts]
    graph_concept_ids = {item["id"] for item in concepts_for_graph}
    evidence_by_id = {item["evidence_id"]: item for item in evidence_store.values()}
    for concept in concepts_for_graph:
        nodes.append({"id": concept["id"], "node_type": "concept", "label": concept["normalized_name"], "document_frequency": concept["document_frequency"], "relevance_score": concept["relevance_score"], "evidence_ids": concept["evidence_ids"]})

    edges = []
    for concept in concepts_for_graph:
        for document_id in concept["document_ids"]:
            refs = [item for item in concept["evidence_ids"] if item in evidence_by_id and evidence_by_id[item]["document_id"] == document_id]
            if refs:
                edges.append({"source": concept["id"], "target": f"document:{document_id}", "relationship_type": "mentioned_in", "weight": counts_by_doc[document_id].get(concept["normalized_name"], 0), "document_ids": [document_id], "evidence_ids": refs[:2], "explanation": "The extracted term occurs in the source document."})
        if concept["document_frequency"] > 1:
            edges.append({"source": concept["id"], "target": "corpus:selected", "relationship_type": "shared_across_papers", "weight": concept["document_frequency"], "document_ids": concept["document_ids"], "evidence_ids": concept["evidence_ids"], "explanation": "Distinct selected papers contain this normalized term; this is corpus-relative overlap, not a novelty claim."})
    for mention in methodology_mentions:
        if mention["concept_id"] in graph_concept_ids:
            edges.append({"source": mention["concept_id"], "target": f"document:{mention['document_id']}", "relationship_type": "methodology_context_mention", "weight": 1, "document_ids": [mention["document_id"]], "evidence_ids": mention["evidence_ids"], "explanation": "The passage is in a methodology-oriented context or contains an author-action cue; this is contextual evidence, not proof the paper used or evaluated the concept."})
    edges.extend(edge for edge in cooccurrence if edge["source"] in graph_concept_ids and edge["target"] in graph_concept_ids)
    edge_priority = {"shared_across_papers": 0, "methodology_context_mention": 1, "co_occurs_with": 2, "mentioned_in": 3}
    edges.sort(key=lambda item: (edge_priority.get(item["relationship_type"], 9), -item["weight"], item["source"], item["target"]))
    edges_truncated = len(edges) > settings.knowledge_max_edges
    if edges_truncated:
        # A pure global prefix let shared/mention edges consume the cap before the
        # user could see any co-occurrence edges. Select deterministically by type.
        groups: dict[str, list[dict]] = defaultdict(list)
        for edge in edges:
            groups[edge["relationship_type"]].append(edge)
        ordered_types = sorted(groups, key=lambda kind: edge_priority.get(kind, 9))
        selected_edges = []
        cursor = 0
        while len(selected_edges) < settings.knowledge_max_edges and ordered_types:
            kind = ordered_types[cursor % len(ordered_types)]
            if groups[kind]:
                selected_edges.append(groups[kind].pop(0))
            if not groups[kind]:
                ordered_types.remove(kind)
                cursor = 0
            else:
                cursor += 1
        edges = selected_edges

    categories: dict[str, set[str]] = defaultdict(set)
    for doc in documents:
        if doc.category:
            categories[doc.id].add(doc.category)
    category_overlap = []
    for concept in shared:
        source_categories = sorted({documents_by_id[identifier].category for identifier in concept["document_ids"] if documents_by_id[identifier].category})
        if len(source_categories) > 1:
            category_overlap.append({"concept_id": concept["id"], "concept": concept["normalized_name"], "document_ids": concept["document_ids"], "document_categories": source_categories, "evidence_ids": concept["evidence_ids"], "scope_note": "Overlap is based on stored document categories and selected papers only."})

    challenge_cues = re.compile(r"\b(?:challenge|challenges|issue|issues|problem|problems|risk|risks|barrier|barriers|limitation|limitations|bottleneck|bottlenecks)\b", re.IGNORECASE)
    challenge_terms = []
    for concept in concepts:
        matching = []
        for evidence_id in concept["evidence_ids"]:
            evidence = next((item for item in evidence_store.values() if item["evidence_id"] == evidence_id), None)
            if evidence and challenge_cues.search(evidence["excerpt"]):
                matching.append(evidence_id)
        if matching:
            challenge_terms.append({"concept_id": concept["id"], "concept": concept["normalized_name"], "document_frequency": concept["document_frequency"], "evidence_ids": matching})

    elapsed_ms = max(0.0, (datetime.now().astimezone() - started).total_seconds() * 1000)
    result = {
        "papers_analyzed": len(documents),
        "document_ids": doc_ids,
        "documents": [{
            "document_id": doc.id,
            "title": doc.title,
            "filename": doc.original_filename,
            "category": doc.category,
            "page_count": doc.page_count,
            "authors": (analyses[doc.id].extracted_metadata or {}).get("authors"),
            "publication_year": (analyses[doc.id].extracted_metadata or {}).get("publication_year"),
            "journal_or_conference": (analyses[doc.id].extracted_metadata or {}).get("journal_or_conference"),
            "metadata_sources": {key: value for key, value in (analyses[doc.id].extracted_metadata or {}).items() if key.endswith("_source") and key in {"authors_source", "publication_year_source", "venue_source", "title_source"}},
            "detected_sections": analyses[doc.id].sections or [],
        } for doc in documents],
        "concepts": concepts,
        "concept_count": len(concepts),
        "shared_concepts": shared,
        "shared_concept_count": len(shared),
        "unique_concepts": unique,
        "unique_concept_count": len(unique),
        "entities": entities,
        "entity_count": distinct_entities,
        "entities_returned": len(entities),
        "entities_truncated": entities_truncated,
        "methodology_mentions": methodology_mentions,
        "finding_candidates": finding_candidates,
        "technical_challenge_candidates": challenge_terms,
        "cross_category_overlap": category_overlap,
        "evidence": list(evidence_store.values()),
        "graph": {"nodes": nodes, "edges": edges, "node_count": len(nodes), "edge_count": len(edges), "nodes_truncated": len(concepts) > len(concepts_for_graph), "edges_truncated": edges_truncated, "max_nodes": settings.knowledge_max_nodes, "max_edges": settings.knowledge_max_edges, "minimum_cooccurrence_sentences": settings.knowledge_min_cooccurrence},
        "methods_used": ["latest completed NLP v2 analysis, including extracted technical concepts, author keywords, saved keywords, TF-IDF, entities, metadata, and detected sections", "local spaCy noun-phrase extraction over current indexed chunks when available", "Unicode normalization, conservative plural folding, and exact source-text n-gram occurrence counts", "sentence-level co-occurrence; no embeddings are recomputed"],
        "bibliography_filter": {"excluded_indexed_chunks": reference_chunks_excluded, "reference_pages_by_document": reference_pages_by_doc, "basis": "stored NLP v2 References/Bibliography section page ranges; chunks that overlap those pages are excluded from terms, evidence, findings, and graph relationships"},
        "knowledge_algorithm_version": KNOWLEDGE_ALGORITHM_VERSION,
        "normalization_policy": "Unicode compatibility normalization, case folding, whitespace and hyphen normalization, conservative English plural folding with ambiguous endings retained; ambiguous abbreviations are never expanded. Observed surface forms remain attached as aliases. Generic academic and publisher phrases are filtered.",
        "relevance_calculation": "0.65 × distinct-paper document frequency ratio + 0.35 × occurrence count divided by the maximum occurrence count in this run. When available, the selected list reserves the highest-ranked evidence-backed single-paper concept per selected paper before filling remaining slots. Scores are run-relative prioritization signals, not importance or scientific quality.",
        "uniqueness_note": "Unique means found in one paper within this selected corpus only; it is not global research novelty.",
        "entity_limitation": "Entities reuse general-purpose spaCy labels and may misclassify technical names; every returned entity has source text evidence and should be reviewed.",
        "finding_limitation": "Finding rows are exact passages selected by result-language cues. They are candidates for review, not verified summaries or validated scientific conclusions.",
        "stop_word_source": stop_source,
        "noun_phrase_candidates_observed": noun_phrase_count,
        "noun_phrase_warning": spacy_error,
        "duration_ms": round(elapsed_ms, 2),
        "minimum_document_frequency": minimum_document_frequency,
        "maximum_concepts": maximum_concepts,
        "graph_max_nodes": settings.knowledge_max_nodes,
        "graph_max_edges": settings.knowledge_max_edges,
    }
    validate_knowledge_evidence(result, documents, chunks_by_doc)
    result["duration_ms"] = round(max(0.0, (datetime.now().astimezone() - started).total_seconds() * 1000), 2)
    return result


def validate_llm_findings(output: LLMFindingsOutput, evidence_by_id: dict[str, dict]) -> list[dict]:
    if output.insufficient_evidence and output.findings:
        raise ValueError("insufficient evidence response included claims")
    valid = []
    for finding in output.findings:
        refs = [evidence_by_id.get(identifier) for identifier in finding.evidence_ids]
        if any(ref is None for ref in refs) or len(set(finding.evidence_ids)) != len(finding.evidence_ids):
            raise ValueError("unknown or duplicate evidence identifier")
        doc_ids = {ref["document_id"] for ref in refs}
        if finding.scope == "cross_paper" and len(doc_ids) < 2:
            raise ValueError("cross-paper finding lacks evidence from two papers")
        cited_text = " ".join(ref["excerpt"] for ref in refs)
        for number in _NUMBER_UNIT_RE.findall(finding.statement):
            if normalize_concept(number) not in normalize_concept(cited_text):
                raise ValueError("numeric value or unit is absent from cited evidence")
        valid.append({"statement": finding.statement, "scope": finding.scope, "evidence_ids": finding.evidence_ids, "document_ids": sorted(doc_ids), "review_note": "Model-generated synthesis; citation links were validated, but entailment requires human review."})
    if not output.insufficient_evidence and not valid:
        raise ValueError("model returned no evidence-backed findings")
    return valid


def enrich_findings_with_ollama(result: dict) -> dict:
    candidates = result.get("finding_candidates", [])
    if not candidates:
        return {"status": "insufficient_evidence", "model_name": settings.ollama_model, "generation_time_ms": 0.0, "findings": [], "message": "No result-cue passages were available for optional local synthesis."}
    evidence_by_id = {item["evidence_id"]: item for item in result.get("evidence", [])}
    context_items = []
    allowed_ids = set()
    for candidate in candidates:
        for evidence_id in candidate["evidence_ids"]:
            evidence = evidence_by_id.get(evidence_id)
            if evidence and evidence_id not in allowed_ids and len(context_items) < 18:
                context_items.append({"evidence_id": evidence_id, "document_id": evidence["document_id"], "page_start": evidence["page_start"], "page_end": evidence["page_end"], "passage": evidence["excerpt"]})
                allowed_ids.add(evidence_id)
    context = json.dumps(context_items, ensure_ascii=False)
    context = context[:min(8000, settings.rag_max_context_chars)]
    prompt = (
        "Extract at most 6 concise reported findings from these exact passages. Use only supplied evidence. "
        "Do not add facts, identifiers, pages, numbers, or units. Keep every numeric value and unit exactly as written in cited passages. "
        "Use paper_specific for every finding supported by one document and discuss only that paper. Use cross_paper only when cited evidence IDs include at least two distinct document IDs. "
        "Return insufficient_evidence=true and an empty findings list when the passages do not support a finding.\n\n"
        + context
    )
    raw, duration_ms = generate(
        "You extract evidence-grounded reported findings from research passages. Never fill gaps from prior knowledge.",
        prompt,
        output_schema=LLMFindingsOutput.model_json_schema(),
    )
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        output = LLMFindingsOutput.model_validate_json(cleaned)
    except ValidationError as exc:
        raise KnowledgeLLMValidationError("malformed_structured_output", duration_ms) from exc
    # Only allow evidence explicitly included in this one bounded model call.
    try:
        validated = validate_llm_findings(output, {key: value for key, value in evidence_by_id.items() if key in allowed_ids})
    except ValueError as exc:
        reason = str(exc)
        category = (
            "invalid_cross_paper_scope" if "cross-paper" in reason else
            "invalid_or_unprovided_evidence_id" if "evidence identifier" in reason else
            "unsupported_numeric_value" if "numeric value" in reason else
            "missing_evidence" if "no evidence-backed" in reason else
            "evidence_validation_failed"
        )
        raise KnowledgeLLMValidationError(category, duration_ms) from exc
    return {"status": "insufficient_evidence" if output.insufficient_evidence else "completed", "model_name": settings.ollama_model, "generation_time_ms": round(duration_ms, 2), "findings": validated, "message": None}


def _current_inputs(db: Session, document_ids: list[str]):
    documents = [db.get(Document, identifier) for identifier in document_ids]
    if any(document is None for document in documents):
        raise ValueError("A selected paper was deleted")
    doc_list: list[Document] = documents  # type: ignore[assignment]
    analyses: dict[str, NLPAnalysis] = {}
    indexes: dict[str, SemanticIndexJob] = {}
    fingerprints = {}
    for doc in doc_list:
        eligible, reason, analysis, index = knowledge_document_readiness(db, doc)
        if not eligible:
            raise ValueError(reason or "A selected paper is not ready")
        analyses[doc.id] = analysis
        indexes[doc.id] = index
        fingerprints[doc.id] = _source_fingerprint(doc, analysis, index)
    return doc_list, analyses, indexes, fingerprints


def fingerprints_are_current(db: Session, run: KnowledgeRun) -> bool:
    try:
        _, _, _, current = _current_inputs(db, run.document_ids)
        return current == run.source_fingerprints
    except (ValueError, TypeError):
        return False


def run_knowledge_extraction(run_id: str, session_factory) -> None:
    db = session_factory()
    try:
        run = db.get(KnowledgeRun, run_id)
        if run is None:
            return
        run.status = "processing"
        run.started_at = utc_now()
        db.commit()
        documents, analyses, indexes, current = _current_inputs(db, run.document_ids)
        if current != run.source_fingerprints:
            raise ValueError("Selected papers changed after this extraction was queued")
        result = extract_core_knowledge(
            db,
            documents,
            analyses,
            indexes,
            minimum_document_frequency=run.options["minimum_document_frequency"],
            maximum_concepts=run.options["maximum_concepts"],
        )
        if run.options.get("include_llm_findings"):
            try:
                result["llm_findings"] = enrich_findings_with_ollama(result)
            except (OllamaUnavailable, OllamaModelMissing) as exc:
                logger.warning("Optional knowledge findings unavailable (%s)", type(exc).__name__)
                result["llm_findings"] = {"status": "unavailable", "model_name": settings.ollama_model, "generation_time_ms": None, "findings": [], "message": "The configured local model is unavailable; deterministic knowledge extraction completed."}
            except KnowledgeLLMValidationError as exc:
                logger.warning("Optional knowledge findings rejected (%s)", exc.category)
                result["llm_findings"] = {"status": "failed", "failure_category": exc.category, "model_name": settings.ollama_model, "generation_time_ms": exc.generation_time_ms, "findings": [], "message": "Optional model output failed evidence validation; deterministic extraction completed."}
            except (OllamaTimeout, OllamaGenerationFailed, OllamaInvalidResponse, ValidationError, ValueError) as exc:
                logger.warning("Optional knowledge findings rejected (%s)", type(exc).__name__)
                result["llm_findings"] = {"status": "failed", "failure_category": type(exc).__name__, "model_name": settings.ollama_model, "generation_time_ms": None, "findings": [], "message": "Optional model output was unavailable or failed evidence validation; deterministic extraction completed."}
        else:
            result["llm_findings"] = {"status": "not_requested", "model_name": settings.ollama_model, "generation_time_ms": None, "findings": [], "message": None}
        run.result = result
        run.status = "completed_with_warnings" if result.get("noun_phrase_warning") or result["llm_findings"]["status"] in {"unavailable", "failed"} else "completed"
        run.error_message = None
        run.completed_at = utc_now()
        db.commit()
    except Exception as exc:
        logger.exception("Knowledge run %s failed (%s)", run_id, type(exc).__name__)
        db.rollback()
        run = db.get(KnowledgeRun, run_id)
        if run:
            run.status = "failed"
            run.error_message = "Knowledge extraction could not complete. Confirm selected papers still have current NLP and semantic indexes, then retry."
            run.completed_at = utc_now()
            db.commit()
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE_RUNS.discard(run_id)
        db.close()


_ACTIVE_RUNS: set[str] = set()
_ACTIVE_LOCK = threading.Lock()


def reserve_run(run_id: str) -> bool:
    with _ACTIVE_LOCK:
        if _ACTIVE_RUNS:
            return False
        _ACTIVE_RUNS.add(run_id)
        return True


def active_runs() -> bool:
    with _ACTIVE_LOCK:
        return bool(_ACTIVE_RUNS)


def serialize_run(run: KnowledgeRun, *, include_result: bool = True, is_stale: bool = False) -> dict:
    value = {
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
        value["result"] = run.result
    elif run.result:
        # Run-history cards need summary counts only. The graph is retrieved on demand
        # from /runs/{id}/graph; embedding every saved graph here bloats list responses.
        value["summary"] = {key: run.result.get(key) for key in ("papers_analyzed", "concept_count", "shared_concept_count", "unique_concept_count", "entity_count") if key in run.result}
    return value
