import json

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.database.session import Base, get_db
from app.main import create_app
from app.models.document import Document
from app.models.semantic import SemanticChunk, SemanticIndexJob
from app.services.semantic.embeddings import EmbeddingModelUnavailable, vector_from_blob


def make_pdf(*page_text: str) -> bytes:
    pdf = pymupdf.open()
    for content in page_text:
        page = pdf.new_page()
        if content:
            page.insert_text((72, 72), content)
    result = pdf.tobytes()
    pdf.close()
    return result


@pytest.fixture
def semantic_client(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{(tmp_path / 'semantic-test.db').as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    monkeypatch.setattr(settings, "storage_dir_value", str(tmp_path / "storage"))
    monkeypatch.setattr(settings, "max_upload_size_mb", 25)
    monkeypatch.setattr(settings, "semantic_chunk_target_tokens", 450)
    monkeypatch.setattr(settings, "semantic_chunk_overlap_tokens", 75)
    app = create_app(initialize_database=False)

    def override_db():
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_db
    with TestClient(app) as client:
        yield client, session_factory
    app.dependency_overrides.clear()
    engine.dispose()


def fake_embed(texts, *, allow_download):
    vectors = []
    for text in texts:
        lowered = text.casefold()
        if "quantum" in lowered:
            vectors.append([0.0, -1.0])
        elif any(term in lowered for term in ("fault", "redundant", "availability", "distributed", "failure", "recover", "reliability", "node", "consensus")):
            vectors.append([1.0, 0.0])
        elif any(term in lowered for term in ("garden", "plant", "soil", "sunlight", "crop")):
            vectors.append([0.0, 1.0])
        else:
            vectors.append([0.6, 0.8])
    result = np.asarray(vectors, dtype=np.float32)
    result /= np.linalg.norm(result, axis=1, keepdims=True)
    return result, 2


def upload(client, title, *pages):
    response = client.post("/api/documents/upload", files={"file": (f"{title}.pdf", make_pdf(*pages), "application/pdf")}, data={"title": title})
    assert response.status_code == 201, response.text
    return response.json()


def install_fake_embedder(monkeypatch, counter=None):
    def run(texts, *, allow_download):
        if counter is not None:
            counter.append(len(texts))
        return fake_embed(texts, allow_download=allow_download)

    monkeypatch.setattr("app.services.semantic.indexing.embed_texts", run)
    monkeypatch.setattr("app.api.semantic.embed_texts", run)


def test_indexing_search_filters_chunks_persistence_and_reindex(monkeypatch, semantic_client):
    client, factory = semantic_client
    calls = []
    install_fake_embedder(monkeypatch, calls)
    paper = upload(
        client,
        "Fault Recovery Study",
        "Distributed systems use redundant replicas to preserve service availability.",
        "When a node fails, consensus detects faults and replays logs for failure recovery.",
    )
    garden = upload(client, "Garden Study", "Garden plants rely on soil moisture, sunlight, and crop rotation.")

    queued = client.post(f"/api/semantic/index/{paper['id']}")
    assert queued.status_code == 202, queued.text
    status_data = client.get(f"/api/semantic/index/status/{paper['id']}").json()
    assert status_data["status"] == "indexed"
    assert status_data["chunk_count"] == 1
    assert "all-MiniLM-L6-v2" in status_data["embedding_model"]

    chunks = client.get(f"/api/semantic/documents/{paper['id']}/chunks").json()
    assert chunks["status"] == "indexed" and chunks["total"] == 1
    assert (chunks["items"][0]["page_start"], chunks["items"][0]["page_end"]) == (1, 2)
    assert "redundant replicas" in chunks["items"][0]["chunk_text"]
    with factory() as session:
        stored = session.scalar(select(SemanticChunk).where(SemanticChunk.document_id == paper["id"]))
        assert len(vector_from_blob(stored.embedding, stored.embedding_dimension)) == 2

    indexed_calls = len(calls)
    client.post(f"/api/semantic/index/{paper['id']}")
    assert len(calls) == indexed_calls

    exact = client.post("/api/semantic/search", json={"query": "redundant replicas", "top_k": 5}).json()
    paraphrase = client.post("/api/semantic/search", json={"query": "How do distributed services stay available after a machine fails?"}).json()
    assert exact.get("result_count") == 1, exact
    assert paraphrase["results"][0]["document_id"] == paper["id"]
    assert paraphrase["results"][0]["document_title"] == "Fault Recovery Study"
    assert paraphrase["results"][0]["page_start"] == 1
    assert paraphrase["results"][0]["similarity_score"] == pytest.approx(1.0)
    assert "not a probability" in exact["score_description"]

    filtered = client.post("/api/semantic/search", json={
        "query": "How do distributed services recover after a failure?",
        "document_ids": [garden["id"]],
    }).json()
    assert filtered["result_count"] == 0
    across = client.post("/api/semantic/search", json={"query": "distributed fault recovery", "top_k": 10}).json()
    assert across["result_count"] == 1
    none = client.post("/api/semantic/search", json={"query": "quantum entanglement", "minimum_similarity": 0.25}).json()
    assert none["result_count"] == 0
    thresholded = client.post("/api/semantic/search", json={"query": "fault reliability", "minimum_similarity": 1.01})
    assert thresholded.status_code == 422

    reindexed = client.post(f"/api/semantic/reindex/{paper['id']}")
    assert reindexed.status_code == 202
    assert client.get(f"/api/semantic/index/status/{paper['id']}").json()["status"] == "indexed"
    with factory() as session:
        assert session.scalar(select(func.count()).select_from(SemanticChunk).where(SemanticChunk.document_id == paper["id"])) == 1

    assert client.delete(f"/api/semantic/index/{paper['id']}").status_code == 204
    assert client.get(f"/api/semantic/index/status/{paper['id']}").json()["status"] == "not_indexed"
    assert client.get(f"/api/semantic/documents/{paper['id']}/chunks").json()["total"] == 0


def test_search_validation_missing_documents_empty_ids_and_model_failure(monkeypatch, semantic_client):
    client, _ = semantic_client
    assert client.post("/api/semantic/search", json={"query": "   "}).status_code == 422
    assert client.post("/api/semantic/search", json={"query": "query", "document_ids": ["missing"]}).status_code == 404
    assert client.post("/api/semantic/search", json={"query": "query", "document_ids": ["x", "x"]}).status_code == 422
    assert client.post("/api/semantic/search", json={"query": "query", "top_k": 1000}).status_code == 422

    def unavailable(*_, **__):
        raise EmbeddingModelUnavailable("model is not cached")

    monkeypatch.setattr("app.api.semantic.embed_texts", unavailable)
    response = client.post("/api/semantic/search", json={"query": "a query"})
    assert response.status_code == 503
    assert "model is not cached" in response.json()["detail"]


def test_failed_index_is_reported_without_failing_upload(monkeypatch, semantic_client):
    client, _ = semantic_client
    item = upload(client, "Still Stored", "A valid extracted paragraph remains stored if indexing fails.")

    def unavailable(*_, **__):
        raise EmbeddingModelUnavailable("The model could not be downloaded; check network access.")

    monkeypatch.setattr("app.services.semantic.indexing.embed_texts", unavailable)
    assert client.post(f"/api/semantic/index/{item['id']}").status_code == 202
    index = client.get(f"/api/semantic/documents/{item['id']}/index").json()
    assert index["status"] == "failed"
    assert "model could not be downloaded" in index["error_message"]
    assert client.get(f"/api/documents/{item['id']}").status_code == 200


def test_no_text_document_rejected_and_document_deletion_cleans_index(monkeypatch, semantic_client):
    client, factory = semantic_client
    install_fake_embedder(monkeypatch)
    scanned = upload(client, "Scanned", "")
    assert scanned["processing_status"] == "no_text"
    assert client.post(f"/api/semantic/index/{scanned['id']}").status_code == 422

    item = upload(client, "Delete Test", "This temporary test paper can be deleted safely.")
    assert client.post(f"/api/semantic/index/{item['id']}").status_code == 202
    with factory() as session:
        assert session.scalar(select(func.count()).select_from(SemanticChunk).where(SemanticChunk.document_id == item["id"])) > 0
        assert session.get(SemanticIndexJob, item["id"]) is not None
    assert client.delete(f"/api/documents/{item['id']}").status_code == 204
    with factory() as session:
        assert session.scalar(select(func.count()).select_from(SemanticChunk).where(SemanticChunk.document_id == item["id"])) == 0
        assert session.get(SemanticIndexJob, item["id"]) is None
        assert session.get(Document, item["id"]) is None


def test_index_listing_and_model_cache_status(monkeypatch, semantic_client):
    client, _ = semantic_client
    item = upload(client, "List Test", "An extracted page available for index selection.")
    monkeypatch.setattr("app.api.semantic.model_is_cached", lambda: False)
    model = client.get("/api/semantic/model-status").json()
    assert model["cached"] is False and model["state"] == "not_downloaded"
    indexes = client.get("/api/semantic/indexes").json()
    assert indexes["total"] == 1
    assert indexes["items"][0]["document_id"] == item["id"]
    assert indexes["items"][0]["status"] == "not_indexed"
