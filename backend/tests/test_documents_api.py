import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.database.session import Base, get_db
from app.main import create_app
from app.models.document import Document


def make_pdf(*page_text: str) -> bytes:
    pdf = pymupdf.open()
    for content in page_text:
        page = pdf.new_page()
        if content:
            page.insert_text((72, 72), content)
    data = pdf.tobytes()
    pdf.close()
    return data


@pytest.fixture
def client(tmp_path, monkeypatch):
    database = tmp_path / "test-contextiq.db"
    engine = create_engine(
        f"sqlite:///{database.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(settings, "storage_dir_value", str(tmp_path / "storage"))
    monkeypatch.setattr(settings, "max_upload_size_mb", 25)
    application = create_app(initialize_database=False)

    def override_db():
        session = TestingSession()
        try:
            yield session
        finally:
            session.close()

    application.dependency_overrides[get_db] = override_db
    with TestClient(application) as test_client:
        yield test_client
    application.dependency_overrides.clear()
    engine.dispose()


def upload(client, name="paper.pdf", content=None, mime="application/pdf", **form):
    content = make_pdf("A test passage about research systems.") if content is None else content
    return client.post("/api/documents/upload", files={"file": (name, content, mime)}, data=form)


def test_health_endpoint_checks_database(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {
        "application": "ContextIQ",
        "status": "healthy",
        "database": "connected",
        "version": "1.0.0",
    }


def test_database_initialization_creates_documents_table(tmp_path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'schema.db').as_posix()}")
    Base.metadata.create_all(engine)
    assert {"documents", "nlp_analyses"} <= set(inspect(engine).get_table_names())
    engine.dispose()


def test_valid_pdf_upload_extracts_text_and_metadata(client):
    response = upload(client, "paper.pdf", make_pdf("Page one research text.", "Page two results."), title="A title", category="NLP")
    assert response.status_code == 201
    data = response.json()
    assert data["title"] == "A title"
    assert data["original_filename"] == "paper.pdf"
    assert data["file_size"] > 0
    assert data["page_count"] == 2
    assert data["upload_status"] == "completed"
    assert data["processing_status"] == "completed"
    assert data["has_extracted_text"] is True
    assert data["created_at"].endswith("Z") or "+00:00" in data["created_at"]
    text_response = client.get(f"/api/documents/{data['id']}/text")
    assert text_response.status_code == 200
    assert [page["page_number"] for page in text_response.json()["pages"]] == [1, 2]
    assert "Page one research text." in text_response.json()["pages"][0]["text"]
    assert "Page two results." in text_response.json()["pages"][1]["text"]


def test_duplicate_pdf_is_rejected_without_creating_an_extra_record_or_file(client):
    pdf = make_pdf("A stable duplicate-detection test paper.")
    first = upload(client, "original.pdf", pdf)
    assert first.status_code == 201
    before = client.get("/api/documents?limit=100").json()["total"]

    duplicate = upload(client, "renamed-copy.pdf", pdf)

    assert duplicate.status_code == 409
    assert first.json()["id"] in duplicate.json()["detail"]
    assert client.get("/api/documents?limit=100").json()["total"] == before
    upload_dir = client.get("/api/documents?limit=100").json()["items"][0]
    assert upload_dir["original_filename"] == "original.pdf"


def test_upload_rejects_invalid_extension(client):
    response = upload(client, "paper.txt", b"not a PDF", "text/plain")
    assert response.status_code == 415


def test_upload_rejects_wrong_mime_type(client):
    response = upload(client, "paper.pdf", make_pdf("content"), "image/png")
    assert response.status_code == 415


def test_upload_rejects_corrupted_pdf(client):
    response = upload(client, "broken.pdf", b"%PDF not a valid document")
    assert response.status_code == 400
    assert "readable PDF" in response.json()["detail"]


def test_upload_rejects_empty_file(client):
    response = upload(client, "empty.pdf", b"")
    assert response.status_code == 400
    assert "empty" in response.json()["detail"]


def test_upload_rejects_oversized_file(client, monkeypatch):
    monkeypatch.setattr(settings, "max_upload_size_mb", 1)
    response = upload(client, "large.pdf", b"%PDF-" + b"x" * (1024 * 1024 + 8))
    assert response.status_code == 413


def test_list_pagination_search_filter_and_sort(client):
    upload(client, "alpha-study.pdf", make_pdf("alpha"), title="Alpha Methods", category="NLP")
    upload(client, "beta-study.pdf", make_pdf("beta"), title="Beta Results", category="AI")
    upload(client, "alpha-review.pdf", make_pdf("review"), title="Alpha Review", category="NLP")
    assert client.get("/api/documents?search=alpha").json()["total"] == 2
    assert client.get("/api/documents?search=beta-study").json()["total"] == 1
    assert client.get("/api/documents?category=NLP").json()["total"] == 2
    assert client.get("/api/documents?processing_status=completed").json()["total"] == 3
    page = client.get("/api/documents?offset=1&limit=1&sort=oldest").json()
    assert len(page["items"]) == 1
    assert page["offset"] == 1
    assert page["total"] == 3


def test_document_details_omit_extracted_text(client):
    item = upload(client).json()
    detail = client.get(f"/api/documents/{item['id']}")
    assert detail.status_code == 200
    assert detail.json()["has_extracted_text"] is True
    assert "extracted_text" not in detail.json()
    assert "file_path" not in detail.json()


def test_text_endpoint_supports_page_selection_and_pagination(client):
    item = upload(client, content=make_pdf("first page", "second page", "third page")).json()
    selected = client.get(f"/api/documents/{item['id']}/text?page_number=2").json()
    assert selected["offset"] == 1
    assert len(selected["pages"]) == 1
    assert "second page" in selected["pages"][0]["text"]
    paged = client.get(f"/api/documents/{item['id']}/text?offset=1&limit=1").json()
    assert paged["pages"][0]["page_number"] == 2
    assert client.get(f"/api/documents/{item['id']}/text?page_number=4").status_code == 404


def test_missing_document_returns_404(client):
    assert client.get("/api/documents/missing-id").status_code == 404
    assert client.get("/api/documents/missing-id/text").status_code == 404
    assert client.delete("/api/documents/missing-id").status_code == 404


def test_delete_removes_record_pdf_and_extracted_text(client):
    item = upload(client).json()
    from app.services.pdf_service import safe_storage_path

    record_path = safe_storage_path(f"uploads/{item['stored_filename']}")
    stored_text = settings.extracted_text_dir / f"{item['id']}.json"
    assert record_path.exists() and stored_text.exists()
    assert client.delete(f"/api/documents/{item['id']}").status_code == 204
    assert not record_path.exists() and not stored_text.exists()
    assert client.get(f"/api/documents/{item['id']}").status_code == 404


def test_delete_tolerates_missing_stored_files(client):
    item = upload(client).json()
    (settings.upload_dir / item["stored_filename"]).unlink()
    assert client.delete(f"/api/documents/{item['id']}").status_code == 204


def test_document_persists_in_database_after_client_request(client):
    item = upload(client, title="Persistent record").json()
    restarted = client.get("/api/documents")
    assert restarted.status_code == 200
    assert restarted.json()["items"][0]["id"] == item["id"]
    with TestClient(create_app(initialize_database=False)) as second_client:
        second_client.app.dependency_overrides[get_db] = client.app.dependency_overrides[get_db]
        assert second_client.get(f"/api/documents/{item['id']}").json()["title"] == "Persistent record"


def test_no_extractable_text_has_explicit_status_and_response(client):
    item = upload(client, "scanned.pdf", make_pdf("" )).json()
    assert item["processing_status"] == "no_text"
    assert item["has_extracted_text"] is False
    response = client.get(f"/api/documents/{item['id']}/text")
    assert response.status_code == 200
    assert response.json()["text_available"] is False
    assert response.json()["message"] == "Text extraction unavailable. This PDF may contain scanned pages."
    assert response.json()["pages"] == [{"page_number": 1, "text": ""}]
