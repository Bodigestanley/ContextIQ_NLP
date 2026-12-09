import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.database.session import Base, get_db
from app.main import create_app
from app.models.document import Document
from app.models.nlp_analysis import NLPAnalysis


def make_pdf(*pages: str) -> bytes:
    pdf = pymupdf.open()
    for text in pages:
        page = pdf.new_page()
        page.insert_text((72, 72), text)
    data = pdf.tobytes()
    pdf.close()
    return data


@pytest.fixture
def nlp_client(tmp_path, monkeypatch):
    db_path = tmp_path / "nlp-test.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    testing_session = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    monkeypatch.setattr(settings, "storage_dir_value", str(tmp_path / "storage"))
    monkeypatch.setattr(settings, "max_upload_size_mb", 25)
    monkeypatch.setattr(settings, "nlp_max_text_chars", 1_000_000)
    app = create_app(initialize_database=False)

    def override_db():
        session = testing_session()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_db
    with TestClient(app) as client:
        yield client, testing_session
    app.dependency_overrides.clear()
    engine.dispose()


def upload(client, filename="study.pdf", text="A research model processes useful scientific results."):
    return client.post(
        "/api/documents/upload",
        files={"file": (filename, make_pdf(text), "application/pdf")},
    )


def test_analysis_endpoints_store_and_return_real_pipeline_results(nlp_client):
    client, _ = nlp_client
    source = (
        "Abstract\nWe present a neural network method for protein detection in Microsoft Research, Paris in 2024.\n\n"
        "Introduction\nThe models are detecting proteins."
    )
    item = upload(client, "real-research.pdf", source).json()
    before = client.get(f"/api/documents/{item['id']}/text?page_number=1").json()["pages"][0]["text"]

    response = client.post(f"/api/nlp/documents/{item['id']}/analyze")
    assert response.status_code == 200, response.text
    analysis = response.json()
    assert analysis["status"] in {"completed", "completed_with_warnings"}
    assert analysis["processing_version"] == "nlp-v2"
    assert analysis["metadata"]["title"]
    assert "technical_concepts" in analysis
    assert "sections" in analysis
    assert analysis["statistics"]["word_count"] > 0
    assert analysis["keywords"]
    assert analysis["tfidf"]["scope"] == "document_level"
    assert analysis["abstract_analysis"]["found"] is True
    assert analysis["processed_text_preview"].startswith("We present a neural network")
    assert "Introduction" not in analysis["processed_text_preview"]

    saved = client.get(f"/api/nlp/documents/{item['id']}/analysis")
    assert saved.status_code == 200
    assert saved.json()["analysis_id"] == analysis["analysis_id"]
    assert client.get(f"/api/nlp/documents/{item['id']}/keywords?limit=2").json()["keywords"] == analysis["keywords"][:2]
    entities = client.get(f"/api/nlp/documents/{item['id']}/entities").json()["entities"]
    assert any(entity["text"] == "Microsoft Research" and entity["label"] == "ORG" for entity in entities)
    assert client.get(f"/api/nlp/documents/{item['id']}/entities?label=ORG").json()["entities"]
    assert client.get(f"/api/nlp/documents/{item['id']}/statistics").json()["statistics"] == analysis["statistics"]
    assert client.get(f"/api/nlp/documents/{item['id']}/abstract").json()["found"] is True

    after = client.get(f"/api/documents/{item['id']}/text?page_number=1").json()["pages"][0]["text"]
    assert after == before


def test_document_stats_include_persisted_nlp_analysis_status(nlp_client):
    client, _ = nlp_client
    item = upload(client, "status-paper.pdf").json()

    before = client.get("/api/documents/stats").json()
    assert before["total_documents"] == 1
    assert before["nlp_completed"] == 0
    assert before["nlp_completed_with_warnings"] == 0
    assert before["nlp_processing"] == 0
    assert before["nlp_failed"] == 0

    analysis = client.post(f"/api/nlp/documents/{item['id']}/analyze").json()
    after = client.get("/api/documents/stats").json()
    if analysis["status"] == "completed":
        assert after["nlp_completed"] == 1
        assert after["nlp_completed_with_warnings"] == 0
    else:
        assert after["nlp_completed"] == 0
        assert after["nlp_completed_with_warnings"] == 1


def test_analysis_re_run_reuses_current_version_record(nlp_client):
    client, _ = nlp_client
    item = upload(client).json()
    first = client.post(f"/api/nlp/documents/{item['id']}/analyze").json()
    second = client.post(f"/api/nlp/documents/{item['id']}/analyze").json()
    assert second["analysis_id"] == first["analysis_id"]
    assert second["status"] in {"completed", "completed_with_warnings"}


def test_failed_reanalysis_preserves_previous_valid_result_and_legacy_version(monkeypatch, nlp_client):
    client, testing_session = nlp_client
    item = upload(client, "versioned-study.pdf", "Abstract\nWe evaluate a neural network method.\nIntroduction\nThe method processes data.").json()
    with testing_session() as session:
        legacy = NLPAnalysis(
            id="legacy-v1", document_id=item["id"], status="completed",
            processing_version="nlp-v1", keywords=[{"term": "legacy keyword"}],
        )
        session.add(legacy)
        session.commit()

    first = client.post(f"/api/nlp/documents/{item['id']}/analyze").json()
    assert first["processing_version"] == "nlp-v2"
    before = client.get(f"/api/nlp/documents/{item['id']}/analysis").json()

    def fail(*args, **kwargs):
        raise RuntimeError("injected retry failure")

    monkeypatch.setattr("app.api.nlp.analyze_text", fail)
    response = client.post(f"/api/nlp/documents/{item['id']}/analyze")
    assert response.status_code == 500
    after = client.get(f"/api/nlp/documents/{item['id']}/analysis").json()
    assert after["analysis_id"] == before["analysis_id"]
    assert after["status"] == before["status"]
    assert after["keywords"] == before["keywords"]
    with testing_session() as session:
        rows = session.scalars(select(NLPAnalysis).where(NLPAnalysis.document_id == item["id"])).all()
        assert {(row.id, row.processing_version, row.status) for row in rows} >= {
            ("legacy-v1", "nlp-v1", "completed"),
            (first["analysis_id"], "nlp-v2", first["status"]),
        }
        assert len(rows) == 2


def test_analysis_persists_after_application_client_restart(nlp_client):
    client, testing_session = nlp_client
    item = upload(client).json()
    analyzed = client.post(f"/api/nlp/documents/{item['id']}/analyze").json()
    second_app = create_app(initialize_database=False)

    def override_db():
        session = testing_session()
        try:
            yield session
        finally:
            session.close()

    second_app.dependency_overrides[get_db] = override_db
    with TestClient(second_app) as restarted:
        result = restarted.get(f"/api/nlp/documents/{item['id']}/analysis")
        assert result.status_code == 200
        assert result.json()["analysis_id"] == analyzed["analysis_id"]
        assert result.json()["keywords"] == analyzed["keywords"]
    second_app.dependency_overrides.clear()


def test_missing_and_no_text_documents_are_rejected(nlp_client):
    client, _ = nlp_client
    missing = "00000000-0000-0000-0000-000000000000"
    assert client.post(f"/api/nlp/documents/{missing}/analyze").status_code == 404
    assert client.get(f"/api/nlp/documents/{missing}/analysis").status_code == 404
    scanned = client.post(
        "/api/documents/upload",
        files={"file": ("scanned.pdf", make_pdf(""), "application/pdf")},
    ).json()
    response = client.post(f"/api/nlp/documents/{scanned['id']}/analyze")
    assert response.status_code == 422
    assert client.get(f"/api/nlp/documents/{scanned['id']}/analysis").status_code == 404


def test_corpus_tfidf_compares_selected_documents_and_validates_ids(nlp_client):
    client, _ = nlp_client
    first = upload(client, "one.pdf", "Neural network research studies learning systems.").json()
    second = upload(client, "two.pdf", "Network graphs compare scientific research systems.").json()
    response = client.post("/api/nlp/corpus/tfidf", json={"document_ids": [first["id"], second["id"]]})
    assert response.status_code == 200
    result = response.json()
    assert result["scope"] == "corpus_relative"
    assert len(result["documents"]) == 2
    assert all(doc["terms"] for doc in result["documents"])
    assert client.post("/api/nlp/corpus/tfidf", json={"document_ids": [first["id"], "missing"]}).status_code == 404
    assert client.post("/api/nlp/corpus/tfidf", json={"document_ids": [first["id"]]}).status_code == 422
    assert client.post("/api/nlp/corpus/tfidf", json={"document_ids": [first["id"], first["id"]]}).status_code == 422


def test_nlp_text_limit_and_duplicate_running_request(nlp_client, monkeypatch):
    client, _ = nlp_client
    item = upload(client).json()
    monkeypatch.setattr(settings, "nlp_max_text_chars", 8)
    assert client.post(f"/api/nlp/documents/{item['id']}/analyze").status_code == 413
    monkeypatch.setattr(settings, "nlp_max_text_chars", 1_000_000)
    from app.api.nlp import _analysis_lock

    lock = _analysis_lock(item["id"])
    lock.acquire()
    try:
        response = client.post(f"/api/nlp/documents/{item['id']}/analyze")
        assert response.status_code == 409
    finally:
        lock.release()


def test_document_delete_cascades_persisted_analysis(nlp_client):
    client, testing_session = nlp_client
    item = upload(client).json()
    client.post(f"/api/nlp/documents/{item['id']}/analyze")
    assert client.delete(f"/api/documents/{item['id']}").status_code == 204
    with testing_session() as session:
        assert session.scalar(select(func.count()).select_from(NLPAnalysis)) == 0
        assert session.get(Document, item["id"]) is None


def test_processing_error_is_saved_without_exposing_exception(monkeypatch, nlp_client):
    client, testing_session = nlp_client
    item = upload(client).json()

    def fail(*args, **kwargs):
        raise RuntimeError("secret internal path C:\\private\\data")

    monkeypatch.setattr("app.api.nlp.analyze_text", fail)
    response = client.post(f"/api/nlp/documents/{item['id']}/analyze")
    assert response.status_code == 500
    assert "private" not in response.text
    with testing_session() as session:
        analysis = session.scalar(select(NLPAnalysis).where(NLPAnalysis.document_id == item["id"]))
        assert analysis.status == "failed"
        assert analysis.error_message == "NLP processing failed; see server logs for details."
