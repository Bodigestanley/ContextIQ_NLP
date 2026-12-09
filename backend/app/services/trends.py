from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
import unicodedata
import warnings
from collections import Counter, defaultdict
from datetime import datetime
from uuid import uuid4

import numpy as np
from pydantic import ValidationError
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.document import Document, utc_now
from app.models.nlp_analysis import NLPAnalysis
from app.models.semantic import SemanticChunk, SemanticIndexJob
from app.models.trends import TrendRun
from app.services.comparison import document_readiness
from app.services.freshness import document_metadata_hash, nlp_outputs_hash, semantic_index_revision
from app.services.nlp.stop_words import PROTECTED_TERMS, get_english_stop_words
from app.services.semantic.embeddings import vector_from_blob
from app.services.semantic.indexing import source_hash
from app.services.pdf_service import safe_storage_path

logger = logging.getLogger("contextiq.trends")
_RANDOM_STATE = 42
_ANALYSIS_VERSION = "trends-v2.4"
_REFERENCE_HEADING = re.compile(r"(?im)^\s*(?:references|bibliography|works\s+cited|references\s+and\s+notes)\s*[:.]?\s*$")
_RESEARCH_HEADING = re.compile(r"(?im)^\s*(?:\d+(?:\.\d+)*\s+)?(?:abstract|introduction|background|related\s+work|method(?:ology)?|materials\s+and\s+methods|results|discussion|conclusions?|limitations?|future\s+(?:work|research)|open\s+challenges)\s*[:.]?\s*$")
_YEAR = r"((?:19|20)\d{2})"
_PUBLICATION_CUE = re.compile(rf"(?i)(?:\b(?:date\s+of\s+publication|publication\s+date|published\s+online)\b[^\n]{{0,60}}?|\bpublication\s+year\s*[:=]\s*){_YEAR}")
_JOURNAL_YEAR = re.compile(rf"(?im)^.{{0,140}}?\({_YEAR}\)\s+\d+\s*[:(]")
_CONFERENCE_YEAR = re.compile(rf"(?i)\b(?:conference|proceedings|NIPS|NeurIPS|NAACL|ACL|ICLR|ICML|CVPR|AAAI)\b[^\n]{{0,100}}?{_YEAR}")
_COPYRIGHT_YEAR = re.compile(rf"(?i)(?:©|copyright)\s*.{{0,50}}?{_YEAR}")
_DEFAULT_STOP = {
    "paper", "papers", "study", "studies", "article", "articles", "research", "results", "result", "method", "methods",
    "approach", "approaches", "proposed", "section", "sections", "page", "pages", "figure", "figures", "fig", "table", "tables", "et", "al",
    "author", "authors", "corresponding", "received", "revised", "accepted", "published", "online", "available", "doi", "vol",
    "volume", "issue", "number", "journal", "conference", "proceedings", "university", "department", "license", "licenses",
    "creative", "commons", "attribution", "copyright", "permission", "rights", "reserved", "springer", "elsevier", "ieee", "acm",
    "using", "used", "use", "shown", "show", "also", "however", "therefore", "thus", "across", "among", "within", "based",
    "include", "includes", "including", "provide", "provides", "present", "presents", "discuss", "discusses", "study", "studied",
    "one", "two", "three", "first", "second", "different", "various", "new", "existing", "recent", "many", "several", "may", "might",
}
_ACTIVE_RUNS: set[str] = set()
_ACTIVE_LOCK = threading.Lock()


class TrendInputError(ValueError):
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


def _fingerprint(document: Document, analysis: NLPAnalysis, index: SemanticIndexJob) -> dict:
    return {
        "text_hash": source_hash(document.extracted_text or ""),
        "document_metadata_hash": document_metadata_hash(document),
        "nlp_id": analysis.id,
        "nlp_version": analysis.processing_version,
        "nlp_output_hash": nlp_outputs_hash(analysis, fields=("keywords", "entities", "tfidf", "abstract_analysis", "extracted_metadata", "technical_concepts", "sections", "statistics")),
        "nlp_analysis_id": analysis.id,
        "nlp_version": analysis.processing_version,
        "embedding_model": index.embedding_model,
        "semantic_source_hash": index.source_hash,
        "semantic_index_revision": semantic_index_revision(index),
        "analysis_version": _ANALYSIS_VERSION,
        "analysis_settings": {
            "max_features": settings.trend_max_features,
            "default_topics": settings.trend_default_topics,
            "max_topics": settings.trend_max_topics,
            "max_clusters": settings.trend_max_clusters,
            "random_state": _RANDOM_STATE,
        },
    }


def _current_inputs(db: Session, document_ids: list[str]):
    documents: list[Document] = []
    analyses: dict[str, NLPAnalysis] = {}
    indexes: dict[str, SemanticIndexJob] = {}
    fingerprints = {}
    for identifier in document_ids:
        document = db.get(Document, identifier)
        if document is None:
            raise TrendInputError("A selected paper was deleted")
        eligible, reason, _, index = document_readiness(db, document)
        analysis = db.scalar(select(NLPAnalysis).where(
            NLPAnalysis.document_id == identifier,
            NLPAnalysis.processing_version == "nlp-v2",
            NLPAnalysis.status.in_(["completed", "completed_with_warnings"]),
        ).order_by(NLPAnalysis.processed_at.desc()))
        if not eligible or analysis is None or index is None or index.status != "indexed":
            raise TrendInputError(reason or "A current NLP v2 analysis and semantic index are required")
        documents.append(document)
        analyses[identifier] = analysis
        indexes[identifier] = index
        fingerprints[identifier] = _fingerprint(document, analysis, index)
    return documents, analyses, indexes, fingerprints


def _prepare_document_text(text: str, title: str = "") -> tuple[str, bool, bool]:
    normalized = unicodedata.normalize("NFKC", text or "").replace("\u00ad", "")
    # PDF extraction commonly keeps the first abstract sentence on the same
    # line as the heading (for example, "ABSTRACT Internet of Things...").
    # Match the section label at line start so author/affiliation front matter
    # does not leak into the topic vocabulary.
    abstract_heading = re.search(r"(?im)^\s*abstract\b", normalized[:max(1, min(20000, int(len(normalized) * 0.2)))])
    front_matter_removed = abstract_heading is not None
    if abstract_heading:
        title = str(title or "").strip()
        if len(title.split()) < 2 or re.fullmatch(r"[\w.-]{5,}", title):
            title = ""
        normalized = (title + "\n" if title else "") + normalized[abstract_heading.start():]
    matches = [match for match in _REFERENCE_HEADING.finditer(normalized) if match.start() >= len(normalized) * 0.55]
    references_removed = bool(matches)
    if matches:
        normalized = normalized[:matches[0].start()]
    normalized = re.sub(r"https?://\S+|www\.\S+", " ", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\b(?:19|20)\d{2}\b", " ", normalized)
    normalized = re.sub(r"[^\w\s+./-]", " ", normalized, flags=re.UNICODE)
    return re.sub(r"\s+", " ", normalized).strip(), references_removed, front_matter_removed


def _reference_ranges(analysis: NLPAnalysis) -> list[tuple[int, int]]:
    ranges = []
    for item in analysis.sections or []:
        if not re.search(r"reference|bibliograph|works_cited", str(item.get("name", "")), re.I):
            continue
        try:
            start = int(item["page_start"])
            end = int(item.get("page_end") or start)
        except (KeyError, TypeError, ValueError):
            continue
        if start > 0 and end >= start:
            ranges.append((start, end))
    return ranges


def _analysis_model_text(document: Document, analysis: NLPAnalysis) -> tuple[str, bool, bool, str]:
    """Build a page-aware scientific text view; preserve body text before an in-page References heading."""
    try:
        payload = json.loads(safe_storage_path(document.extracted_text_path).read_text(encoding="utf-8"))
        pages = payload.get("pages", []) if isinstance(payload, dict) else []
        if not pages:
            raise ValueError("stored page text is unavailable")
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        cleaned, refs, front = _prepare_document_text(document.extracted_text or "", document.title)
        return cleaned, refs, front, "extracted_text_fallback"

    references = _reference_ranges(analysis)
    non_reference_pages = set()
    for item in analysis.sections or []:
        if re.search(r"reference|bibliograph|works_cited|author_keywords", str(item.get("name", "")), re.I):
            continue
        try:
            non_reference_pages.update(range(int(item["page_start"]), int(item.get("page_end") or item["page_start"]) + 1))
        except (KeyError, TypeError, ValueError):
            continue

    kept_pages = []
    references_removed = False
    for page in pages:
        number = page.get("page_number")
        text = page.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        page_number = int(number) if isinstance(number, int) else None
        in_reference_range = page_number is not None and any(start <= page_number <= end for start, end in references)
        # NLP page spans can include a conclusion on the same mixed page as references.
        # Only default the page to references when no other scientific section overlaps it.
        in_references = in_reference_range and page_number not in non_reference_pages
        retained_lines = []
        for line in text.splitlines():
            if _REFERENCE_HEADING.match(line):
                in_references = True
                references_removed = True
                continue
            if _RESEARCH_HEADING.match(line):
                in_references = False
            if in_references:
                references_removed = True
                continue
            retained_lines.append(line)
        page_text = "\n".join(retained_lines).strip()
        if page_text:
            kept_pages.append(page_text)
    cleaned, refs_by_heading, front = _prepare_document_text("\n\n".join(kept_pages), document.title)
    return cleaned, references_removed or refs_by_heading, front, "nlp_v2_page_sections"


def _stop_words(analyses: dict[str, NLPAnalysis] | None = None) -> tuple[list[str], str, str | None]:
    words, source, warning = get_english_stop_words()
    words.difference_update(PROTECTED_TERMS)
    words.update(_DEFAULT_STOP)
    words.difference_update({"ai", "ml", "iot", "api", "gpu", "cpu", "blockchain", "cloud", "network", "security"})
    words.update({"dk", "et al", "values", "value", "length", "number"})
    baseline_stop_words = set(words)
    for analysis in (analyses or {}).values():
        terms = [str(item.get("term", "") if isinstance(item, dict) else item) for item in (analysis.keywords or [])]
        terms.extend(str(item.get("name") or item.get("text") or "") if isinstance(item, dict) else str(item) for item in (analysis.technical_concepts or []))
        protected = {token.casefold() for term in terms for token in re.findall(r"[A-Za-z][A-Za-z0-9.+-]*", term)}
        # NLP output can contain accidental function words and stop-word-only
        # fragments. Preserve domain terms, but never let an NLP keyword make
        # a standard or local boilerplate stop word eligible for topic terms.
        words.difference_update(protected - baseline_stop_words)
    return sorted(words), source, warning


def _canonical_term_map(analyses: dict[str, NLPAnalysis]) -> dict[str, str]:
    """Restore saved acronym casing in lowercase TF-IDF feature labels."""
    canonical = {}
    for analysis in analyses.values():
        for field, key in ((analysis.keywords or [], "term"), (analysis.technical_concepts or [], "name")):
            for item in field:
                value = str(item.get(key) or item.get("text") or "").strip() if isinstance(item, dict) else str(item).strip()
                normalized = re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()
                if normalized and any(char.isupper() for char in value):
                    canonical.setdefault(normalized, value)
    return canonical


def _build_vectorizer(documents: list[Document], analyses: dict[str, NLPAnalysis] | None = None):
    stop_words, source, stop_warning = _stop_words(analyses)
    max_df = 0.98 if len(documents) >= 10 else 1.0
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words=stop_words,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b(?:[a-zA-Z][a-zA-Z0-9][a-zA-Z0-9.-]*|[0-9][a-zA-Z][a-zA-Z0-9.-]*)\b",
        max_features=max(100, min(settings.trend_max_features, 10000)),
        max_df=max_df,
        min_df=1,
        sublinear_tf=True,
        dtype=np.float64,
    )
    cleaned, reference_removal, front_matter_removal = [], {}, {}
    source_by_document = {}
    for document in documents:
        if analyses and document.id in analyses:
            value, removed, front_removed, provenance = _analysis_model_text(document, analyses[document.id])
        else:
            value, removed, front_removed = _prepare_document_text(document.extracted_text or "", document.title)
            provenance = "legacy_text_fallback"
        cleaned.append(value)
        reference_removal[document.id] = removed
        front_matter_removal[document.id] = front_removed
        source_by_document[document.id] = provenance
    try:
        matrix = vectorizer.fit_transform(cleaned)
    except ValueError as exc:
        if "empty vocabulary" not in str(exc).lower() and "no terms remain" not in str(exc).lower():
            raise
        matrix = None
    return vectorizer, matrix, source, stop_warning, reference_removal, front_matter_removal, source_by_document


def _research_chunk_text(chunk: SemanticChunk, analysis: NLPAnalysis) -> str:
    ranges = _reference_ranges(analysis)
    if not ranges:
        return chunk.chunk_text
    start_page, end_page = chunk.page_start, chunk.page_end or chunk.page_start
    overlaps_reference = start_page is not None and any(start_page <= end and end_page >= start for start, end in ranges)
    if not overlaps_reference:
        return chunk.chunk_text
    non_reference_pages = set()
    for item in analysis.sections or []:
        if re.search(r"reference|bibliograph|works_cited|author_keywords", str(item.get("name", "")), re.I):
            continue
        try:
            non_reference_pages.update(range(int(item["page_start"]), int(item.get("page_end") or item["page_start"]) + 1))
        except (KeyError, TypeError, ValueError):
            continue
    reference_start = min(start for start, _ in ranges)
    in_references = start_page is not None and start_page >= reference_start and not any(start_page <= page <= (end_page or start_page) for page in non_reference_pages)
    kept = []
    for line in chunk.chunk_text.splitlines():
        if _REFERENCE_HEADING.match(line):
            in_references = True
            continue
        if _RESEARCH_HEADING.match(line):
            in_references = False
        if not in_references:
            kept.append(line)
    return "\n".join(kept).strip()


def _load_chunks(db: Session, document_ids: list[str], indexes: dict[str, SemanticIndexJob], analyses: dict[str, NLPAnalysis] | None = None) -> dict[str, list[SemanticChunk]]:
    chunks = {}
    for identifier in document_ids:
        index = indexes[identifier]
        rows = db.scalars(select(SemanticChunk).where(
            SemanticChunk.document_id == identifier,
            SemanticChunk.embedding_model == index.embedding_model,
            SemanticChunk.source_hash == index.source_hash,
            SemanticChunk.embedding_status == "indexed",
        ).order_by(SemanticChunk.chunk_index)).all()
        chunks[identifier] = [chunk for chunk in rows if not analyses or _research_chunk_text(chunk, analyses[identifier])]
    return chunks


def _add_evidence(document: Document, chunk: SemanticChunk, excerpt: str, evidence: list[dict], seen: dict[tuple, str]) -> str | None:
    excerpt = re.sub(r"\s+", " ", excerpt).strip()
    if not excerpt:
        return None
    if len(excerpt) > 700:
        excerpt = excerpt[:697].rstrip() + "..."
    key = (document.id, chunk.chunk_id, chunk.page_start, chunk.page_end, excerpt)
    if key not in seen:
        evidence_id = f"T{len(evidence) + 1}"
        seen[key] = evidence_id
        evidence.append({
            "evidence_id": evidence_id,
            "document_id": document.id,
            "document_title": document.title,
            "chunk_id": chunk.chunk_id,
            "page_start": chunk.page_start,
            "page_end": chunk.page_end,
            "excerpt": excerpt,
        })
    return seen[key]


def _year_for_document(document: Document, chunks: list[SemanticChunk], evidence: list[dict], seen: dict[tuple, str], analysis: NLPAnalysis | None = None) -> dict:
    nlp_metadata = (analysis.extracted_metadata or {}) if analysis else {}
    extracted_year = nlp_metadata.get("publication_year")
    extracted_source = str(nlp_metadata.get("publication_year_source") or "")
    if extracted_year and extracted_source == "first_page_publication_statement" and re.fullmatch(r"(?:19|20)\d{2}", str(extracted_year)):
        return {"year": int(extracted_year), "source_type": extracted_source, "evidence_id": None, "confidence": "source_metadata"}
    if extracted_year and extracted_source not in {"", "unavailable", "first_page_publication_statement"}:
        return {"year": None, "source_type": "uncertain_metadata_cue", "candidate_year": int(extracted_year) if re.fullmatch(r"(?:19|20)\d{2}", str(extracted_year)) else None, "metadata_source": extracted_source, "evidence_id": None, "confidence": "uncertain"}
    metadata = document.metadata_dict
    for key in ("publication_year", "publicationYear", "publication year"):
        value = str(metadata.get(key, "")).strip()
        if re.fullmatch(r"(?:19|20)\d{2}", value):
            return {"year": int(value), "source_type": "document_publication_metadata", "evidence_id": None, "confidence": "metadata"}

    first_pages = [chunk for chunk in chunks if chunk.page_start is not None and chunk.page_end is not None and chunk.page_start <= 2 and chunk.page_end <= 2]
    candidates: list[tuple[int, int, SemanticChunk, str, str]] = []
    # Priority order: explicit publication date, journal issue line, conference proceedings, then copyright notice.
    patterns = [(1, _PUBLICATION_CUE, "explicit_publication_date"), (2, _JOURNAL_YEAR, "journal_issue_line"),
                (3, _CONFERENCE_YEAR, "conference_or_proceedings_line")]
    for chunk in first_pages:
        for line in chunk.chunk_text.splitlines():
            line = line.strip()
            if not line or len(line) > 240:
                continue
            for priority, pattern, source_type in patterns:
                match = pattern.search(line)
                if match:
                    year = int(match.group(1))
                    if 1900 <= year <= datetime.now().year + 1:
                        candidates.append((priority, year, chunk, line, source_type))
    if not candidates:
        copyright_years = set()
        for chunk in first_pages:
            for match in _COPYRIGHT_YEAR.finditer(chunk.chunk_text):
                value = int(match.group(1))
                if 1900 <= value <= datetime.now().year + 1:
                    copyright_years.add(value)
        if len(copyright_years) == 1:
            return {"year": None, "source_type": "uncertain_copyright_year", "candidate_year": next(iter(copyright_years)), "evidence_id": None, "confidence": "uncertain"}
        return {"year": None, "source_type": "not_found", "evidence_id": None, "confidence": None}
    best_priority = min(item[0] for item in candidates)
    best = [item for item in candidates if item[0] == best_priority]
    years = {item[1] for item in best}
    if len(years) != 1:
        return {"year": None, "source_type": "ambiguous_first_page_cues", "evidence_id": None, "candidate_years": sorted(years), "confidence": None}
    _, year, chunk, line, source_type = best[0]
    evidence_id = _add_evidence(document, chunk, line, evidence, seen)
    return {"year": year, "source_type": source_type, "evidence_id": evidence_id, "confidence": "source_cue"}


def _document_vectors(documents: list[Document], chunks_by_doc: dict[str, list[SemanticChunk]]) -> tuple[list[str], np.ndarray, dict[str, list[str]]]:
    represented, errors = [], {}
    for document in documents:
        valid, invalid = [], []
        for chunk in chunks_by_doc[document.id]:
            try:
                valid.append(vector_from_blob(chunk.embedding, chunk.embedding_dimension))
            except ValueError:
                invalid.append(chunk.chunk_id)
        if invalid:
            errors[document.id] = invalid
        if not valid:
            errors[document.id] = errors.get(document.id, []) + ["no_valid_indexed_chunks"]
            continue
        mean = np.mean(np.stack(valid), axis=0)
        norm = float(np.linalg.norm(mean))
        if not np.isfinite(mean).all() or norm <= 1e-12:
            errors[document.id] = errors.get(document.id, []) + ["invalid_document_mean"]
            continue
        represented.append((document.id, mean / norm))
    if represented:
        dimensions = Counter(vector.shape[0] for _, vector in represented)
        expected_dimension = min((dimension for dimension, count in dimensions.items() if count == max(dimensions.values())))
        for identifier, vector in represented:
            if vector.shape[0] != expected_dimension:
                errors[identifier] = errors.get(identifier, []) + ["embedding_dimension_mismatch"]
        represented = [(identifier, vector) for identifier, vector in represented if vector.shape[0] == expected_dimension]
    identifiers = [identifier for identifier, _ in represented]
    vectors = [vector for _, vector in represented]
    if vectors:
        return identifiers, np.stack(vectors).astype(np.float64), errors
    return identifiers, np.empty((0, 0), dtype=np.float64), errors


def _choose_clusters(vectors: np.ndarray, requested: int | None) -> tuple[int | None, str, list[dict]]:
    n = len(vectors)
    if n < 3:
        return None, "At least 3 represented papers are required to evaluate meaningful clusters and silhouette scores.", []
    unique_count = int(np.unique(np.round(vectors, decimals=8), axis=0).shape[0])
    maximum = min(6, n - 1, unique_count)
    if maximum < 2:
        return None, "Stored document vectors are identical or degenerate; clustering was skipped.", []
    candidates = [requested] if requested is not None else list(range(2, maximum + 1))
    scores = []
    for count in candidates:
        if count is None or count < 2 or count >= n or count > unique_count:
            continue
        estimator = KMeans(n_clusters=count, random_state=_RANDOM_STATE, n_init=10, algorithm="lloyd")
        labels = estimator.fit_predict(vectors)
        distinct_labels = len(set(labels.tolist()))
        score = None
        if 2 <= distinct_labels < n:
            try:
                score = float(silhouette_score(vectors, labels, metric="cosine"))
            except ValueError:
                score = None
        scores.append({"cluster_count": count, "silhouette_score": round(score, 6) if score is not None else None, "cluster_sizes": dict(Counter(labels.tolist()))})
    if not scores:
        return None, "No valid cluster count produced distinct clusters for these vectors.", []
    valid_scores = [item for item in scores if item["silhouette_score"] is not None]
    if requested is not None:
        selected = scores[0]
        return selected["cluster_count"], "Manual cluster count; silhouette is a descriptive geometric diagnostic only.", scores
    if not valid_scores:
        return None, "Silhouette scoring was not mathematically applicable to the candidate partitions.", scores
    selected = max(valid_scores, key=lambda item: (item["silhouette_score"], -item["cluster_count"]))
    return selected["cluster_count"], "Automatic selection maximized cosine silhouette over valid k=2..min(6, n-1, unique vectors). The score does not establish scientific validity.", scores


def _representative_topic_passages(topic_vector: np.ndarray, top_terms: list[dict], documents: list[Document], chunks_by_doc: dict[str, list[SemanticChunk]], vectorizer: TfidfVectorizer, doc_scores: np.ndarray, topic_index: int, threshold: float, evidence: list[dict], seen: dict[tuple, str], analyses: dict[str, NLPAnalysis] | None = None, maximum: int = 3) -> list[dict]:
    term_to_index = {term: index for index, term in enumerate(vectorizer.get_feature_names_out())}
    normalized = topic_vector / max(1e-12, float(np.linalg.norm(topic_vector)))
    docs_by_id = {document.id: document for document in documents}
    doc_row_by_id = {document.id: row for row, document in enumerate(documents)}
    candidates = []
    for row, document in enumerate(documents):
        if doc_scores[row, topic_index] < threshold and int(np.argmax(doc_scores[row])) != topic_index:
            continue
        for chunk in chunks_by_doc[document.id]:
            source_text = _research_chunk_text(chunk, analyses[document.id]) if analyses else chunk.chunk_text
            if not source_text:
                continue
            vector = vectorizer.transform([source_text])
            score = float(np.asarray(vector.dot(normalized)).reshape(-1)[0])
            if score > 0:
                candidates.append((score, document.id, chunk, source_text))
    candidates.sort(key=lambda item: (-item[0], docs_by_id[item[1]].title.casefold(), item[2].chunk_index))
    output, used_docs = [], set()
    for score, document_id, chunk, source_text in candidates:
        if document_id in used_docs:
            continue
        evidence_id = _add_evidence(docs_by_id[document_id], chunk, source_text, evidence, seen)
        if evidence_id:
            present = [term["term"] for term in top_terms if term["term"].casefold() in source_text.casefold()][:5]
            output.append({"document_id": document_id, "document_title": docs_by_id[document_id].title, "evidence_id": evidence_id, "association_score": round(float(doc_scores[doc_row_by_id[document_id], topic_index]), 6), "passage_relevance_score": round(score, 6), "matching_topic_terms": present})
            used_docs.add(document_id)
        if len(output) >= maximum:
            break
    return output


def analyze_trends(db: Session, documents: list[Document], analyses: dict[str, NLPAnalysis], indexes: dict[str, SemanticIndexJob], *, topic_count: int | None, cluster_count: int | None, top_term_count: int) -> dict:
    started = time.perf_counter()
    ids = [document.id for document in documents]
    if topic_count is not None and topic_count > len(documents):
        raise TrendInputError("topic_count cannot exceed the selected paper count")
    if cluster_count is not None and cluster_count >= len(documents):
        raise TrendInputError("cluster_count must be less than the selected paper count")

    stage_started = time.perf_counter()
    vectorizer, text_matrix, stop_source, stop_warning, reference_removal, front_matter_removal, text_provenance = _build_vectorizer(documents, analyses)
    preprocessing_ms = (time.perf_counter() - stage_started) * 1000
    stage_started = time.perf_counter()
    chunks_by_doc = _load_chunks(db, ids, indexes, analyses)
    vectors_ids, doc_vectors, vector_errors = _document_vectors(documents, chunks_by_doc)
    vector_ms = (time.perf_counter() - stage_started) * 1000
    vector_positions = {identifier: index for index, identifier in enumerate(vectors_ids)}
    evidence: list[dict] = []
    evidence_seen: dict[tuple, str] = {}
    publication = {document.id: _year_for_document(document, chunks_by_doc[document.id], evidence, evidence_seen, analyses[document.id]) for document in documents}

    n_documents = len(documents)
    n_features = int(text_matrix.shape[1]) if text_matrix is not None else 0
    canonical_terms = _canonical_term_map(analyses)
    requested_topics = topic_count
    actual_topics = 0
    topic_status = "completed"
    topic_warning = None
    topics: list[dict] = []
    topic_weights = np.zeros((n_documents, 0), dtype=np.float64)
    terms = vectorizer.get_feature_names_out() if n_features else np.array([], dtype=str)
    if text_matrix is None or n_features == 0 or text_matrix.nnz == 0:
        topic_status = "insufficient_data"
        topic_warning = "The selected text produced an empty TF-IDF vocabulary after local stop-word and boilerplate filtering."
    else:
        maximum_valid_topics = min(n_documents, n_features, settings.trend_max_topics)
        if topic_count is not None and topic_count > maximum_valid_topics:
            raise TrendInputError(f"topic_count exceeds the valid limit for this corpus and vocabulary ({maximum_valid_topics})")
        actual_topics = topic_count if topic_count is not None else min(settings.trend_default_topics, maximum_valid_topics)
        actual_topics = max(1, actual_topics)
        stage_started = time.perf_counter()
        model = NMF(n_components=actual_topics, init="nndsvda", random_state=_RANDOM_STATE, max_iter=500, solver="cd", tol=1e-4)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            weights = model.fit_transform(text_matrix)
        nmf_ms = (time.perf_counter() - stage_started) * 1000
        topic_weights = weights
        if any(issubclass(item.category, ConvergenceWarning) for item in captured):
            topic_warning = "NMF reached the configured iteration limit; topic terms are returned but may not have fully converged."
        row_sums = weights.sum(axis=1, keepdims=True)
        normalized_weights = np.divide(weights, row_sums, out=np.zeros_like(weights), where=row_sums > 1e-12)
        association_threshold = max(0.20, 0.65 / actual_topics) if actual_topics > 1 else 0.0
        topic_term_rows = []
        for topic_index, component in enumerate(model.components_):
            top_indices = np.argsort(component)[::-1][:top_term_count]
            top_terms = [{"term": canonical_terms.get(re.sub(r"[^a-z0-9]+", " ", str(terms[index]).casefold()).strip(), str(terms[index])), "weight": round(float(component[index]), 8)} for index in top_indices if component[index] > 0]
            topic_term_rows.append(top_terms)
            dominant_docs = [row for row in range(n_documents) if int(np.argmax(normalized_weights[row])) == topic_index]
            associated = [row for row in range(n_documents) if normalized_weights[row, topic_index] >= association_threshold or row in dominant_docs]
            associated_docs = [{"document_id": documents[row].id, "title": documents[row].title, "association_score": round(float(normalized_weights[row, topic_index]), 6), "dominant": row in dominant_docs, "publication_year": publication[documents[row].id]["year"]} for row in associated]
            topics.append({
                "topic_id": f"topic-{topic_index + 1}",
                "label": ", ".join(item["term"] for item in top_terms[:3]) or f"Topic {topic_index + 1}",
                "top_terms": top_terms,
                "associated_papers": associated_docs,
                "dominant_document_count": len(dominant_docs),
                "document_prevalence": len(associated),
                "prevalence_percent": round(100 * len(associated) / n_documents, 2),
                "association_threshold": round(association_threshold, 6),
                "normalized_weight_note": "Normalized NMF association scores within each document; model-derived association, not calibrated probability.",
                "representative_passages": [],
            })
        for topic_index, topic in enumerate(topics):
            topic["representative_passages"] = _representative_topic_passages(
                model.components_[topic_index], topic_term_rows[topic_index], documents, chunks_by_doc,
                vectorizer, normalized_weights, topic_index, association_threshold, evidence, evidence_seen,
                analyses=analyses,
            )
        topic_weights = normalized_weights

    dominant_by_doc = {}
    association_by_doc = {}
    if actual_topics and topic_weights.shape[1]:
        for row, document in enumerate(documents):
            dominant = int(np.argmax(topic_weights[row]))
            dominant_by_doc[document.id] = f"topic-{dominant + 1}"
            association_by_doc[document.id] = {f"topic-{column + 1}": round(float(topic_weights[row, column]), 6) for column in range(actual_topics)}

    cluster_id_by_doc: dict[str, str | None] = {identifier: None for identifier in ids}
    clusters: list[dict] = []
    stage_started = time.perf_counter()
    selected_clusters, cluster_reason, cluster_trials = _choose_clusters(doc_vectors, cluster_count) if len(doc_vectors) else (None, "No valid stored semantic document vectors were available.", [])
    cluster_silhouette = None
    if selected_clusters is not None:
        estimator = KMeans(n_clusters=selected_clusters, random_state=_RANDOM_STATE, n_init=10, algorithm="lloyd")
        labels = estimator.fit_predict(doc_vectors)
        unique_labels = sorted(set(labels.tolist()), key=lambda value: min(vectors_ids[index] for index, label in enumerate(labels) if label == value))
        label_map = {value: f"cluster-{index + 1}" for index, value in enumerate(unique_labels)}
        for identifier, label in zip(vectors_ids, labels, strict=True):
            cluster_id_by_doc[identifier] = label_map[int(label)]
        score_item = next((item for item in cluster_trials if item["cluster_count"] == selected_clusters), None)
        cluster_silhouette = score_item["silhouette_score"] if score_item else None
        for value in unique_labels:
            cluster_id = label_map[value]
            positions = [index for index, label in enumerate(labels) if label == value]
            paper_ids = [vectors_ids[index] for index in positions]
            mean_tfidf = text_matrix[[ids.index(identifier) for identifier in paper_ids]].mean(axis=0) if text_matrix is not None else np.zeros((1, 0))
            if hasattr(mean_tfidf, "toarray"):
                mean_tfidf = mean_tfidf.toarray()
            mean_tfidf = np.asarray(mean_tfidf).ravel()
            term_indices = np.argsort(mean_tfidf)[::-1][:top_term_count]
            cluster_terms = [{"term": str(terms[index]), "weight": round(float(mean_tfidf[index]), 8)} for index in term_indices if len(terms) and mean_tfidf[index] > 0]
            centroid = estimator.cluster_centers_[int(value)]
            ranked_positions = sorted(positions, key=lambda index: (float(np.linalg.norm(doc_vectors[index] - centroid)), documents[ids.index(vectors_ids[index])].title.casefold()))
            clusters.append({
                "cluster_id": cluster_id,
                "label": ", ".join(item["term"] for item in cluster_terms[:3]) or cluster_id,
                "size": len(paper_ids),
                "document_ids": paper_ids,
                "keywords": cluster_terms,
                "representative_document_ids": [vectors_ids[index] for index in ranked_positions[:min(3, len(ranked_positions))]],
            })
    clustering_ms = (time.perf_counter() - stage_started) * 1000

    stage_started = time.perf_counter()
    doc_projection = {identifier: {"x": None, "y": None} for identifier in ids}
    pca_info = {"status": "unavailable", "explained_variance_ratio": None, "total_explained_variance_ratio": None, "description": "PCA is a reduced-dimensional view of stored document embeddings; 2D distances are not exact original embedding distances."}
    if len(doc_vectors) == 1:
        doc_projection[vectors_ids[0]] = {"x": 0.0, "y": 0.0}
        pca_info.update({"status": "single_document", "explained_variance_ratio": [None, None], "total_explained_variance_ratio": None})
    elif len(doc_vectors) >= 2:
        if np.unique(np.round(doc_vectors, decimals=10), axis=0).shape[0] < 2:
            for identifier in vectors_ids:
                doc_projection[identifier] = {"x": 0.0, "y": 0.0}
            pca_info.update({"status": "degenerate", "explained_variance_ratio": [0.0, 0.0], "total_explained_variance_ratio": 0.0})
        else:
            pca = PCA(n_components=2, svd_solver="full")
            projection = pca.fit_transform(doc_vectors)
            for identifier, point in zip(vectors_ids, projection, strict=True):
                doc_projection[identifier] = {"x": round(float(point[0]), 8), "y": round(float(point[1]), 8)}
            ratios = [round(float(value), 8) for value in pca.explained_variance_ratio_]
            pca_info.update({"status": "completed", "explained_variance_ratio": ratios, "total_explained_variance_ratio": round(float(sum(ratios)), 8)})
    pca_ms = (time.perf_counter() - stage_started) * 1000

    documents_result = []
    for row, document in enumerate(documents):
        position = vector_positions.get(document.id)
        documents_result.append({
            "document_id": document.id,
            "title": document.title,
            "filename": document.original_filename,
            "category": document.category,
            "page_count": document.page_count,
            "publication_year": publication[document.id],
            "dominant_topic_id": dominant_by_doc.get(document.id),
            "topic_associations": association_by_doc.get(document.id, {}),
            "cluster_id": cluster_id_by_doc.get(document.id),
            "x": doc_projection[document.id]["x"],
            "y": doc_projection[document.id]["y"],
            "embedding_chunk_count": len(chunks_by_doc[document.id]),
            "embedding_available": position is not None,
            "reference_section_removed": reference_removal[document.id],
        })

    topic_diversity = None
    if topics:
        all_terms = [term["term"] for topic in topics for term in topic["top_terms"]]
        topic_diversity = round(len(set(all_terms)) / len(all_terms), 6) if all_terms else None
    pair_jaccards = []
    topic_relationships = []
    for first in range(len(topics)):
        first_terms = {term["term"] for term in topics[first]["top_terms"][:10]}
        first_docs = {paper["document_id"] for paper in topics[first]["associated_papers"]}
        for second in range(first + 1, len(topics)):
            second_terms = {term["term"] for term in topics[second]["top_terms"][:10]}
            second_docs = {paper["document_id"] for paper in topics[second]["associated_papers"]}
            intersection = sorted(first_terms & second_terms)
            union = first_terms | second_terms
            jaccard = len(intersection) / len(union) if union else 0.0
            pair_jaccards.append(jaccard)
            shared_docs = sorted(first_docs & second_docs)
            if shared_docs or intersection:
                topic_relationships.append({"topic_a_id": topics[first]["topic_id"], "topic_b_id": topics[second]["topic_id"], "shared_paper_count": len(shared_docs), "shared_document_ids": shared_docs, "shared_top_terms": intersection, "top_term_jaccard": round(jaccard, 6), "relationship_note": "Observed document or term overlap; not a causal relationship."})
    top_term_overlap = round(float(np.mean(pair_jaccards)), 6) if pair_jaccards else None

    year_counts = Counter(str(value["year"]) for value in publication.values() if value["year"] is not None)
    year_distribution = [{"year": int(year), "paper_count": count, "document_ids": [doc.id for doc in documents if str(publication[doc.id]["year"]) == year]} for year, count in sorted(year_counts.items(), key=lambda item: int(item[0]))]
    topic_year = []
    for topic in topics:
        by_year = Counter(str(item["publication_year"]) for item in topic["associated_papers"] if item["publication_year"] is not None)
        topic_year.append({"topic_id": topic["topic_id"], "label": topic["label"], "year_counts": [{"year": int(year), "paper_count": count} for year, count in sorted(by_year.items(), key=lambda item: int(item[0]))]})

    topic_cluster_matrix = []
    for topic in topics:
        associated = {paper["document_id"] for paper in topic["associated_papers"]}
        cells = []
        for cluster in clusters:
            selected_docs = sorted(associated & set(cluster["document_ids"]))
            cells.append({"cluster_id": cluster["cluster_id"], "paper_count": len(selected_docs), "document_ids": selected_docs})
        topic_cluster_matrix.append({"topic_id": topic["topic_id"], "label": topic["label"], "clusters": cells})

    topic_category_overlap = []
    for topic in topics:
        grouped: dict[str, list[str]] = defaultdict(list)
        for item in topic["associated_papers"]:
            category = next((document.category for document in documents if document.id == item["document_id"]), None)
            if category:
                grouped[category].append(item["document_id"])
        if len(grouped) > 1:
            topic_category_overlap.append({"topic_id": topic["topic_id"], "label": topic["label"], "categories": [{"category": category, "paper_count": len(document_ids), "document_ids": document_ids} for category, document_ids in sorted(grouped.items())], "scope_note": "Category overlap uses stored document labels; these labels are not independently verified research domains."})

    similarities = []
    for first in range(len(vectors_ids)):
        for second in range(first + 1, len(vectors_ids)):
            value = float(np.dot(doc_vectors[first], doc_vectors[second]))
            similarities.append({"document_a_id": vectors_ids[first], "document_b_id": vectors_ids[second], "cosine_similarity": round(value, 6), "method": "cosine similarity between normalized means of existing indexed chunk embeddings"})
    similarities.sort(key=lambda item: (-item["cosine_similarity"], item["document_a_id"], item["document_b_id"]))

    known_years = sum(1 for value in publication.values() if value["year"] is not None)
    uncertain_years = sum(value.get("confidence") == "uncertain" for value in publication.values())
    unknown_years = n_documents - known_years - uncertain_years
    current_chunk_refs = {
        (document_id, chunk.chunk_id): chunk
        for document_id, chunks in chunks_by_doc.items()
        for chunk in chunks
    }
    evidence_valid = all(
        item["document_id"] in ids
        and (item["document_id"], item["chunk_id"]) in current_chunk_refs
        and current_chunk_refs[(item["document_id"], item["chunk_id"])].page_start == item["page_start"]
        and current_chunk_refs[(item["document_id"], item["chunk_id"])].page_end == item["page_end"]
        and re.sub(r"\s+", " ", item["excerpt"].removesuffix("...")).strip() in re.sub(r"\s+", " ", current_chunk_refs[(item["document_id"], item["chunk_id"])].chunk_text).strip()
        for item in evidence
    )
    if not evidence_valid:
        raise TrendInputError("A representative passage could not be validated against its current indexed source chunk")
    elapsed_ms = (time.perf_counter() - started) * 1000
    warnings_out = [item for item in (stop_warning, topic_warning) if item]
    if any(value != "nlp_v2_page_sections" for value in text_provenance.values()):
        warnings_out.append("Stored page-level PDF text was unavailable for at least one document; that paper used the extracted-text fallback for TF-IDF preprocessing.")
    return {
        "analysis_version": _ANALYSIS_VERSION,
        "papers_analyzed": n_documents,
        "document_ids": ids,
        "documents": documents_result,
        "topics": topics,
        "topic_count": len(topics),
        "requested_topic_count": requested_topics,
        "actual_topic_count": actual_topics,
        "topic_model_status": topic_status,
        "topic_model": {"name": "TF-IDF + Non-negative Matrix Factorization", "random_state": _RANDOM_STATE, "initialization": "nndsvda", "maximum_iterations": 500, "ngram_range": [1, 2], "minimum_document_frequency": 1, "maximum_document_frequency": 0.98 if n_documents >= 10 else 1.0, "feature_count": n_features, "maximum_features": max(100, min(settings.trend_max_features, 10000)), "reference_sections_removed": sum(reference_removal.values()), "front_matter_trimmed": sum(front_matter_removal.values()), "text_source_by_document": text_provenance, "nlp_v2_source_by_document": {identifier: {"analysis_id": analysis.id, "processing_version": analysis.processing_version, "technical_concept_count": len(analysis.technical_concepts or []), "keyword_count": len(analysis.keywords or []), "abstract_status": (analysis.abstract_analysis or {}).get("status"), "section_count": len(analysis.sections or [])} for identifier, analysis in analyses.items()}, "reference_section_policy": "Stored NLP v2 section page ranges and page-level headings identify the bibliography. When research and references share a page, research text before the References heading is retained. Original text is unchanged.", "stop_word_source": stop_source, "association_threshold": round(max(0.20, 0.65 / actual_topics), 6) if actual_topics > 1 else 0.0, "weight_note": "NMF components and normalized document-topic weights are model-derived associations, not calibrated probabilities."},
        "clusters": clusters,
        "cluster_count": len(clusters),
        "requested_cluster_count": cluster_count,
        "clustering": {"status": "completed" if clusters else "not_performed", "method": "KMeans on L2-normalized means of existing stored chunk embeddings", "random_state": _RANDOM_STATE, "selected_k": selected_clusters, "silhouette_metric": "cosine", "silhouette_score": cluster_silhouette, "candidate_scores": cluster_trials, "selection_method": cluster_reason, "silhouette_note": "Silhouette measures geometric partition separation only; it does not establish scientific validity."},
        "similarity_pairs": similarities,
        "projection": {**pca_info, "method": "PCA over L2-normalized document means from saved semantic chunk vectors", "axis_labels": ["PCA component 1", "PCA component 2"], "distance_note": "This 2D projection is for visualization; its distances are not exact distances in the original embedding space."},
        "topic_association_matrix": [{"document_id": doc["document_id"], "title": doc["title"], "dominant_topic_id": doc["dominant_topic_id"], "topic_weights": doc["topic_associations"]} for doc in documents_result],
        "topic_diversity": topic_diversity,
        "topic_diversity_method": "Unique returned top terms divided by all returned top-term slots across topics.",
        "mean_top_term_jaccard_overlap": top_term_overlap,
        "topic_coverage": {"papers_with_dominant_topic": len(dominant_by_doc), "selected_paper_count": n_documents, "percent": round(100 * len(dominant_by_doc) / n_documents, 2) if n_documents else 0.0},
        "topic_relationships": topic_relationships,
        "topic_cluster_associations": topic_cluster_matrix,
        "topic_category_overlap": topic_category_overlap,
        "publication_years": {"known_paper_count": known_years, "unknown_paper_count": unknown_years, "uncertain_paper_count": uncertain_years, "distribution": year_distribution, "topic_prevalence_by_year": topic_year, "uncertain_years": [{"document_id": document.id, "title": document.title, **publication[document.id]} for document in documents if publication[document.id].get("confidence") == "uncertain"], "year_trend_note": "Known publication years use explicit first-page publication statements or structured publication-year metadata. Copyright and citation-metadata years remain uncertain. These are descriptive patterns in the selected corpus only; unknown years are not inferred from upload or file dates."},
        "evidence": evidence,
        "evidence_validation": {"reference_count": len(evidence), "all_references_resolve_to_selected_current_chunks": evidence_valid},
        "input_warnings": warnings_out,
        "vector_warnings": vector_errors,
        "duration_ms": round(elapsed_ms, 2),
        "performance_timings_ms": {"nlp_input_validation_and_fingerprinting": None, "page_text_preprocessing_and_tfidf": round(preprocessing_ms, 2), "stored_chunk_and_embedding_load_and_vector_means": round(vector_ms, 2), "nmf_fit_and_topic_extraction": round(locals().get("nmf_ms", 0.0), 2), "clustering_and_silhouette": round(clustering_ms, 2), "pca": round(pca_ms, 2), "total_analysis": round(elapsed_ms, 2)},
        "performance_note": "Uses each eligible document's extracted text once for TF-IDF (not overlapping chunks) and reuses saved semantic vectors for clustering/projection.",
        "limitations": ["Topics are statistical term groupings; labels are generated from actual top terms and do not claim a paper explicitly names that topic.", "Topic weights are within-document normalized NMF associations, not probabilities.", "Publication-year summaries describe this selected corpus only and include source-cue provenance.", "Semantic clusters and PCA are geometric views of stored embeddings and do not establish scholarly validity."],
    }


def fingerprints_are_current(db: Session, run: TrendRun) -> bool:
    try:
        _, _, _, current = _current_inputs(db, run.document_ids)
        return current == run.source_fingerprints
    except (TrendInputError, TypeError, ValidationError):
        return False


def run_trend_analysis(run_id: str, session_factory) -> None:
    db = session_factory()
    try:
        run = db.get(TrendRun, run_id)
        if run is None:
            return
        run.status = "processing"
        run.started_at = utc_now()
        db.commit()
        documents, analyses, indexes, fingerprints = _current_inputs(db, run.document_ids)
        if fingerprints != run.source_fingerprints:
            raise TrendInputError("Selected source data changed after analysis was queued")
        result = analyze_trends(db, documents, analyses, indexes, **run.options)
        run.result = result
        run.status = "completed_with_warnings" if result["input_warnings"] or result["topic_model_status"] == "insufficient_data" else "completed"
        run.error_message = None
        run.completed_at = utc_now()
        db.commit()
    except Exception as exc:
        logger.exception("Trend analysis run %s failed (%s)", run_id, type(exc).__name__)
        db.rollback()
        run = db.get(TrendRun, run_id)
        if run:
            run.status = "failed"
            run.error_message = str(exc) if isinstance(exc, TrendInputError) else "Topic and trend analysis could not complete. Check selected paper text and current semantic indexes, then retry."
            run.completed_at = utc_now()
            db.commit()
    finally:
        release_run(run_id)
        db.close()


def serialize_run(run: TrendRun, *, include_result: bool = True, is_stale: bool = False) -> dict:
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
        value["summary"] = {key: run.result.get(key) for key in ("papers_analyzed", "topic_count", "cluster_count", "publication_years")}
    return value
