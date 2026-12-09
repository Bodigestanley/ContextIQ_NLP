from __future__ import annotations

import logging
import os
import threading
from time import perf_counter
from pathlib import Path
from typing import Sequence

import numpy as np

from app.core.config import settings

logger = logging.getLogger("contextiq.semantic")
MODEL_ALLOW_PATTERNS = [
    "config.json", "config_sentence_transformers.json", "data_config.json",
    "modules.json", "sentence_bert_config.json", "model.safetensors",
    "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "vocab.txt", "1_Pooling/config.json",
]


class EmbeddingModelUnavailable(RuntimeError):
    pass


_MODEL_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()
_MODEL = None
_MODEL_PATH: Path | None = None


def model_version() -> str:
    return f"{settings.embedding_model_name}@{settings.embedding_model_revision}"


def model_is_loaded() -> bool:
    """Whether this worker already holds the configured embedding model in memory."""
    return _MODEL is not None


def _snapshot(*, allow_download: bool) -> Path:
    try:
        # The normal range-download path is more reliable on local Windows setups
        # without HF Xet credentials; this still downloads only the pinned files.
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import snapshot_download

        settings.embedding_model_cache_dir.mkdir(parents=True, exist_ok=True)
        path = snapshot_download(
            repo_id=settings.embedding_model_name,
            revision=settings.embedding_model_revision,
            cache_dir=str(settings.embedding_model_cache_dir),
            allow_patterns=MODEL_ALLOW_PATTERNS,
            local_files_only=not allow_download,
        )
        return Path(path)
    except Exception as exc:
        if not allow_download:
            raise EmbeddingModelUnavailable(
                "The local embedding model is not cached. Index a document while online to download it once."
            ) from exc
        logger.warning("Embedding model could not be loaded or downloaded (%s)", type(exc).__name__)
        raise EmbeddingModelUnavailable(
            "The local embedding model could not be downloaded. Check network access to Hugging Face, then retry indexing."
        ) from exc


def model_is_cached() -> bool:
    try:
        _snapshot(allow_download=False)
        return True
    except EmbeddingModelUnavailable:
        return False


def _encode_windows(model, texts: Sequence[str]) -> tuple[np.ndarray, list[tuple[int, int]]]:
    tokenizer = model.tokenizer
    max_tokens = max(8, int(model.max_seq_length))
    # `tokenizer.model_max_length` may be set to a very large sentinel to
    # suppress truncation warnings. Never let that exceed the transformer's
    # actual positional embedding table.
    try:
        positional_limit = model[0].auto_model.config.max_position_embeddings
        if isinstance(positional_limit, int) and positional_limit > 0:
            max_tokens = min(max_tokens, positional_limit)
    except (AttributeError, IndexError, TypeError):
        pass
    content_limit = max(1, max_tokens - tokenizer.num_special_tokens_to_add(pair=False))
    overlap = min(32, max(0, content_limit // 8))
    stride = max(1, content_limit - overlap)
    windows: list[str] = []
    ranges: list[tuple[int, int]] = []
    for text in texts:
        encoded = tokenizer(text, add_special_tokens=False, truncation=False)
        token_ids = encoded["input_ids"]
        start_index = len(windows)
        if len(token_ids) <= content_limit:
            windows.append(text)
        else:
            for start in range(0, len(token_ids), stride):
                end = min(start + content_limit, len(token_ids))
                window = tokenizer.decode(
                    token_ids[start:end],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                ).strip()
                if window:
                    windows.append(window)
                if end == len(token_ids):
                    break
        ranges.append((start_index, len(windows)))
    encoded_vectors = np.asarray(model.encode(
        windows,
        batch_size=max(1, settings.semantic_embedding_batch_size),
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
        device="cpu",
    ), dtype=np.float32)
    vectors = []
    for start, end in ranges:
        if start == end:
            raise ValueError("Embedding input produced no usable model-token windows")
        vector = encoded_vectors[start:end].mean(axis=0)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Embedding windows could not be combined")
        vectors.append(vector / norm)
    return np.asarray(vectors, dtype=np.float32), encoded_vectors.shape[1]


def get_model(*, allow_download: bool):
    global _MODEL, _MODEL_PATH
    with _MODEL_LOCK:
        path = _snapshot(allow_download=allow_download)
        if _MODEL is not None and _MODEL_PATH == path:
            return _MODEL
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            torch.set_num_threads(max(1, min(settings.semantic_embedding_cpu_threads, 8)))
            model = SentenceTransformer(str(path), device="cpu", cache_folder=str(settings.embedding_model_cache_dir))
            _MODEL = model
            _MODEL_PATH = path
            return model
        except EmbeddingModelUnavailable:
            raise
        except Exception as exc:
            logger.warning("Embedding model initialization failed (%s)", type(exc).__name__)
            raise EmbeddingModelUnavailable(
                "The cached embedding model could not be initialized. Check the local model cache and retry indexing."
            ) from exc


def embed_texts(texts: Sequence[str], *, allow_download: bool, timings: dict[str, float] | None = None) -> tuple[np.ndarray, int]:
    if not texts:
        return np.empty((0, 0), dtype=np.float32), 0
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Embedding input cannot contain empty text")
    model_started = perf_counter()
    warm_before = model_is_loaded()
    model = get_model(allow_download=allow_download)
    model_initialization_ms = 0.0 if warm_before else (perf_counter() - model_started) * 1000
    encode_started = perf_counter()
    try:
        with _INFERENCE_LOCK:
            vectors, dimension = _encode_windows(model, texts)
    except Exception as exc:
        logger.warning("Embedding generation failed (%s)", type(exc).__name__)
        raise EmbeddingModelUnavailable("Local embedding generation failed. Retry indexing or check the model cache.") from exc
    if timings is not None:
        timings["embedding_model_initialization_ms"] = round(model_initialization_ms, 2)
        timings["query_encode_ms"] = round((perf_counter() - encode_started) * 1000, 2)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts) or vectors.shape[1] < 1:
        raise EmbeddingModelUnavailable("The embedding model returned an unexpected vector shape.")
    if not np.isfinite(vectors).all():
        raise EmbeddingModelUnavailable("The embedding model returned an invalid vector.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise EmbeddingModelUnavailable("The embedding model returned an empty vector.")
    vectors /= norms
    return vectors, int(dimension)


def vector_from_blob(blob: bytes, dimension: int) -> np.ndarray:
    if dimension <= 0 or len(blob) != dimension * np.dtype(np.float32).itemsize:
        raise ValueError("Stored embedding has an invalid byte length")
    vector = np.frombuffer(blob, dtype=np.float32).copy()
    if not np.isfinite(vector).all():
        raise ValueError("Stored embedding contains non-finite values")
    norm = float(np.linalg.norm(vector))
    if norm <= 0:
        raise ValueError("Stored embedding has zero magnitude")
    return vector / norm
