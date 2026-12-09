import numpy as np
import pytest

from app.services.semantic.chunking import chunk_pages
from app.services.semantic.embeddings import EmbeddingModelUnavailable, embed_texts, vector_from_blob
from app.models.semantic import SemanticChunk
from app.services.semantic.retrieval import rank_chunks


def test_chunker_prefers_sentence_boundaries_and_overlaps_segments():
    pages = [{"page_number": 1, "text": "one two. three four. five six."}]
    chunks = chunk_pages(pages, target_tokens=6, overlap_tokens=3)
    assert len(chunks) == 2
    assert chunks[0]["chunk_text"].endswith("three four.")
    assert "three four." in chunks[1]["chunk_text"]
    assert chunks[0]["page_start"] == chunks[0]["page_end"] == 1
    assert chunks[1]["token_count"] <= 6


def test_chunker_preserves_page_ranges_and_unknown_page_numbers():
    chunks = chunk_pages([
        {"page_number": 2, "text": "A source passage on one page."},
        {"page_number": 3, "text": "A second source passage on another page."},
    ], target_tokens=32, overlap_tokens=3)
    assert len(chunks) == 1
    assert (chunks[0]["page_start"], chunks[0]["page_end"]) == (2, 3)
    unknown = chunk_pages([{"text": "Page provenance was not provided."}], target_tokens=32, overlap_tokens=3)
    assert unknown[0]["page_start"] is None and unknown[0]["page_end"] is None


def test_chunker_splits_long_sentences_without_splitting_words():
    text = " ".join(f"word{index}" for index in range(17))
    chunks = chunk_pages([{"page_number": 1, "text": text}], target_tokens=6, overlap_tokens=2)
    assert len(chunks) > 1
    assert all(chunk["token_count"] <= 6 for chunk in chunks)
    assert all(token.startswith("word") for chunk in chunks for token in chunk["chunk_text"].split())
    assert "word0" in chunks[0]["chunk_text"] and "word16" in chunks[-1]["chunk_text"]


@pytest.mark.parametrize(("target", "overlap"), [(0, 0), (5, 5), (2, -1)])
def test_chunker_rejects_invalid_configuration(target, overlap):
    with pytest.raises(ValueError):
        chunk_pages([{"page_number": 1, "text": "Any text."}], target_tokens=target, overlap_tokens=overlap)


def test_chunker_returns_no_empty_chunks():
    assert chunk_pages([{"page_number": 1, "text": "  \n\n   "}]) == []


class _Tokenizer:
    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(self, text, **kwargs):
        return {"input_ids": list(range(len(text.split())))}

    def decode(self, ids, **kwargs):
        return " ".join(f"piece{value}" for value in ids)


class _Model:
    tokenizer = _Tokenizer()
    max_seq_length = 8

    def encode(self, texts, **kwargs):
        return np.array([[3.0, 4.0] for _ in texts], dtype=np.float32)


def test_embedding_generation_normalizes_vectors_and_windows_long_inputs(monkeypatch):
    import app.services.semantic.embeddings as service

    monkeypatch.setattr(service, "get_model", lambda **_: _Model())
    vectors, dimension = embed_texts(["one two three four five six seven eight nine"], allow_download=False)
    assert dimension == 2
    assert vectors.shape == (1, 2)
    assert np.linalg.norm(vectors[0]) == pytest.approx(1.0)


def test_embedding_windows_respect_transformer_positions_if_tokenizer_limit_is_unbounded(monkeypatch):
    import app.services.semantic.embeddings as service

    class Config:
        max_position_embeddings = 8

    class Module:
        auto_model = type("AutoModel", (), {"config": Config()})()

    class UnboundedModel(_Model):
        max_seq_length = 1_000_000_000

        def __getitem__(self, index):
            assert index == 0
            return Module()

        def encode(self, texts, **kwargs):
            assert all(len(text.split()) + 2 <= 8 for text in texts)
            return np.array([[3.0, 4.0] for _ in texts], dtype=np.float32)

    monkeypatch.setattr(service, "get_model", lambda **_: UnboundedModel())
    vectors, _ = embed_texts([" ".join(f"token{index}" for index in range(30))], allow_download=False)
    assert vectors.shape == (1, 2)


def test_embedding_blob_is_safe_validated_float32():
    source = np.array([0.6, 0.8], dtype=np.float32)
    vector = vector_from_blob(source.tobytes(), 2)
    assert vector == pytest.approx(source)
    with pytest.raises(ValueError):
        vector_from_blob(b"bad", 2)


def test_embedding_loader_exposes_actionable_unavailable_error(monkeypatch):
    import app.services.semantic.embeddings as service

    def unavailable(**_):
        raise EmbeddingModelUnavailable("model is offline")

    monkeypatch.setattr(service, "_snapshot", unavailable)
    with pytest.raises(EmbeddingModelUnavailable, match="offline"):
        service.get_model(allow_download=True)


def test_cosine_search_sorts_by_similarity_and_applies_threshold():
    def chunk(name, vector):
        return SemanticChunk(
            chunk_id=name,
            document_id=name,
            chunk_index=0,
            page_start=1,
            page_end=1,
            chunk_text=name,
            token_count=1,
            source_hash="hash",
            embedding_model="model@revision",
            embedding_dimension=2,
            embedding=np.asarray(vector, dtype=np.float32).tobytes(),
            embedding_status="indexed",
        )

    results = rank_chunks(
        np.array([1.0, 0.0], dtype=np.float32),
        [(chunk("lower", [0.8, 0.6]), "lower"), (chunk("best", [1.0, 0.0]), "best")],
        top_k=1,
        minimum_similarity=0.5,
    )
    assert len(results) == 1
    assert results[0][1].chunk_id == "best"
    assert rank_chunks(np.array([1.0, 0.0], dtype=np.float32), [(chunk("low", [0.0, 1.0]), "low")], top_k=5, minimum_similarity=0.2) == []


def test_cached_vectors_reuse_decoding_but_fresh_source_hashes_invalidate(monkeypatch):
    import app.services.semantic.retrieval as retrieval

    retrieval._VECTOR_CACHE.clear()
    calls = []
    original = retrieval.vector_from_blob

    def counted(blob, dimension):
        calls.append(blob)
        return original(blob, dimension)

    monkeypatch.setattr(retrieval, "vector_from_blob", counted)

    def chunk(source_hash):
        return SemanticChunk(
            chunk_id="cache-test-chunk", document_id="cache-test-document", chunk_index=0,
            page_start=1, page_end=1, chunk_text="cache test passage", token_count=3,
            source_hash=source_hash, embedding_model="cache-test-model", embedding_dimension=2,
            embedding=np.array([1.0, 0.0], dtype=np.float32).tobytes(), embedding_status="indexed",
        )

    for source_hash in ("revision-a", "revision-a", "revision-b"):
        rank_chunks(np.array([1.0, 0.0], dtype=np.float32), [(chunk(source_hash), "title")], top_k=1, minimum_similarity=0.0)
    assert len(calls) == 2


def test_rag_selected_document_coverage_keeps_one_hit_per_paper():
    def chunk(name, document, vector):
        return SemanticChunk(
            chunk_id=name, document_id=document, chunk_index=0, page_start=1, page_end=1,
            chunk_text=name, token_count=1, source_hash="hash", embedding_model="model@revision",
            embedding_dimension=2, embedding=np.asarray(vector, dtype=np.float32).tobytes(), embedding_status="indexed",
        )
    ranked = rank_chunks(
        np.array([1.0, 0.0], dtype=np.float32),
        [(chunk("a1", "paper-a", [1.0, 0.0]), "A"), (chunk("a2", "paper-a", [0.99, 0.1]), "A"), (chunk("b1", "paper-b", [0.8, 0.6]), "B")],
        top_k=2, minimum_similarity=0.0, ensure_document_coverage=True,
        selected_document_ids=["paper-a", "paper-b"],
    )
    assert {item[1].document_id for item in ranked} == {"paper-a", "paper-b"}


def test_rag_does_not_force_coverage_when_selection_exceeds_top_k():
    def chunk(name, document, vector):
        return SemanticChunk(
            chunk_id=name, document_id=document, chunk_index=0, page_start=1, page_end=1,
            chunk_text=name, token_count=1, source_hash="hash", embedding_model="model@revision",
            embedding_dimension=2, embedding=np.asarray(vector, dtype=np.float32).tobytes(), embedding_status="indexed",
        )
    ranked = rank_chunks(
        np.array([1.0, 0.0], dtype=np.float32),
        [(chunk("a", "paper-a", [1.0, 0.0]), "A"), (chunk("b", "paper-b", [0.8, 0.6]), "B"), (chunk("c", "paper-c", [0.0, 1.0]), "C")],
        top_k=2, minimum_similarity=0.0, ensure_document_coverage=True,
        selected_document_ids=["paper-a", "paper-b", "paper-c"],
    )
    assert [item[1].document_id for item in ranked] == ["paper-a", "paper-b"]
