"""Stable dependency fingerprints for persisted research analyses."""

import hashlib
import json


def stable_hash(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def document_metadata_hash(document, *, fields=("title", "category", "page_count", "metadata")) -> str:
    values = {
        "title": document.title,
        "category": document.category,
        "page_count": document.page_count,
        "metadata": document.metadata_dict,
    }
    return stable_hash({key: values[key] for key in fields})


def nlp_outputs_hash(analysis, fields=("keywords", "entities", "tfidf")) -> str:
    return stable_hash({field: getattr(analysis, field, None) or ({} if field == "tfidf" else []) for field in fields})


def semantic_index_revision(index) -> dict:
    return {
        "status": index.status,
        "embedding_model": index.embedding_model,
        "source_hash": index.source_hash,
        "chunk_count": index.chunk_count,
    }
