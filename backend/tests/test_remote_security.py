from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from fastapi.testclient import TestClient
from fastapi import Request
from sqlalchemy.orm import sessionmaker
import pymupdf
import numpy as np

from app.core.config import settings
from app.database.session import Base
from app.main import create_app, _REMOTE_REQUESTS, _REMOTE_UPLOADS, _REMOTE_JOBS
from app.models.assistant_chat import AssistantConversation
from app.models.document import Document


def test_remote_records_are_scoped_and_assigned_to_identity():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.info["contextiq_owner_id"] = "alice@example.test"
        alice = AssistantConversation(id="alice-chat", title="Alice private")
        session.add(alice)
        session.commit()
        assert alice.owner_id == "alice@example.test"

    with Session(engine) as session:
        session.info["contextiq_owner_id"] = "bob@example.test"
        assert session.get(AssistantConversation, "alice-chat") is None
        assert session.scalars(select(AssistantConversation)).all() == []
        bob = AssistantConversation(id="bob-chat", title="Bob private")
        session.add(bob)
        session.commit()

    with Session(engine) as session:
        session.info["contextiq_owner_id"] = "alice@example.test"
        assert [row.id for row in session.scalars(select(AssistantConversation)).all()] == ["alice-chat"]
    engine.dispose()


def test_ownership_schema_migration_is_additive_for_existing_rows(tmp_path):
    from sqlalchemy import text
    from app.database.session import _migrate_remote_ownership_columns

    engine = create_engine(f"sqlite:///{(tmp_path / 'legacy.db').as_posix()}")
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE assistant_conversations (id VARCHAR(36) PRIMARY KEY, title VARCHAR(160) NOT NULL, "
            "created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL)"
        ))
        connection.execute(text(
            "INSERT INTO assistant_conversations (id,title,created_at,updated_at) "
            "VALUES ('old-chat','Existing private history','2025-01-01','2025-01-01')"
        ))
    Base.metadata.create_all(engine)
    _migrate_remote_ownership_columns(engine)
    with engine.connect() as connection:
        row = connection.execute(text(
            "SELECT title, owner_id FROM assistant_conversations WHERE id='old-chat'"
        )).one()
        assert tuple(row) == ("Existing private history", "local")
    engine.dispose()


def test_remote_api_keeps_documents_and_chat_history_isolated_by_user(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "remote_mode", True)
    monkeypatch.setattr(settings, "remote_allowed_users_value", "alice@example.test,bob@example.test")
    monkeypatch.setattr(settings, "remote_allowed_hosts_value", "contextiq.example-tailnet.ts.net")
    monkeypatch.setattr(type(settings), "active_storage_dir", property(lambda _settings: tmp_path / "remote_storage"))
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    app = create_app(initialize_database=False)

    def override_get_db(request: Request):
        session = factory()
        session.info["contextiq_owner_id"] = request.state.contextiq_owner_id
        try:
            yield session
        finally:
            session.close()

    from app.database.session import get_db
    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)
    alice_headers = {
        "host": "contextiq.example-tailnet.ts.net",
        "tailscale-user-login": "alice@example.test",
        "origin": "https://contextiq.example-tailnet.ts.net",
    }
    bob_headers = {**alice_headers, "tailscale-user-login": "bob@example.test"}
    assert client.get("/api/documents", headers=alice_headers).json()["total"] == 0
    chat = client.post("/api/assistant/conversations", headers=alice_headers).json()
    renamed = client.patch(
        f"/api/assistant/conversations/{chat['conversation_id']}",
        headers=alice_headers,
        json={"title": "Alice private chat"},
    )
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Alice private chat"
    chat_response = client.post("/api/assistant/chat", headers=alice_headers, json={
        "question": "What does the empty demonstration corpus show?",
        "conversation_id": chat["conversation_id"],
    })
    assert chat_response.status_code == 200
    assert chat_response.json()["insufficient_evidence"] is True
    alice_messages = client.get(f"/api/assistant/conversations/{chat['conversation_id']}/messages", headers=alice_headers)
    assert len(alice_messages.json()["items"]) == 2
    assert client.get("/api/assistant/conversations", headers=alice_headers).json()["items"]
    assert client.get("/api/assistant/conversations", headers=bob_headers).json()["items"] == []
    assert client.get(f"/api/assistant/conversations/{chat['conversation_id']}/messages", headers=bob_headers).status_code == 404
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "Temporary remote isolation test PDF.")
    pdf_bytes = pdf.tobytes()
    pdf.close()
    uploaded = client.post("/api/documents/upload", headers=alice_headers, files={"file": ("isolation-test.pdf", pdf_bytes, "application/pdf")})
    assert uploaded.status_code == 201
    document = uploaded.json()
    assert "file_path" not in document
    with factory() as session:
        session.info["contextiq_owner_id"] = "alice@example.test"
        stored_document = session.get(Document, document["id"])
        assert stored_document.file_path.startswith("users/")
    assert client.get("/api/documents", headers=bob_headers).json()["total"] == 0
    assert client.get(f"/api/documents/{document['id']}", headers=bob_headers).status_code == 404
    assert client.delete(f"/api/documents/{document['id']}", headers=bob_headers).status_code == 404
    assert client.get(f"/api/documents/{document['id']}/text", headers=alice_headers).json()["pages"][0]["text"].startswith("Temporary remote")
    monkeypatch.setattr(
        "app.services.semantic.indexing.embed_texts",
        lambda texts, allow_download: (np.ones((len(texts), 384), dtype=np.float32), 384),
    )
    queued = client.post(f"/api/semantic/index/{document['id']}", headers=alice_headers)
    assert queued.status_code == 202
    index_status = client.get(f"/api/semantic/index/status/{document['id']}", headers=alice_headers)
    assert index_status.json()["status"] == "indexed"
    alice_chunks = client.get(f"/api/semantic/documents/{document['id']}/chunks", headers=alice_headers)
    assert alice_chunks.status_code == 200
    assert alice_chunks.json()["items"]
    assert client.get(f"/api/semantic/index/status/{document['id']}", headers=bob_headers).status_code == 404
    assert client.delete(f"/api/documents/{document['id']}", headers=alice_headers).status_code == 204
    assert settings.active_database_url.endswith("remote_demo/storage/contextiq_remote.db")
    assert "contextiq.db" not in settings.active_database_url
    assert settings.owner_storage_prefix("alice@example.test") != settings.owner_storage_prefix("bob@example.test")
    app.dependency_overrides.clear()
    engine.dispose()


def test_remote_http_guard_rejects_missing_identity_and_wrong_host(monkeypatch):
    monkeypatch.setattr(settings, "remote_mode", True)
    monkeypatch.setattr(settings, "remote_allowed_users_value", "allowed@example.test")
    monkeypatch.setattr(settings, "remote_allowed_hosts_value", "contextiq.example-tailnet.ts.net")
    for table in (_REMOTE_REQUESTS, _REMOTE_UPLOADS, _REMOTE_JOBS):
        table.clear()
    client = TestClient(create_app(initialize_database=False))

    assert client.get("/", headers={"host": "contextiq.example-tailnet.ts.net"}).status_code == 401
    blocked = client.get("/", headers={
        "host": "other.example-tailnet.ts.net",
        "tailscale-user-login": "allowed@example.test",
    })
    assert blocked.status_code == 421
    assert client.get("/", headers={
        "host": "contextiq.example-tailnet.ts.net",
        "tailscale-user-login": "intruder@example.test",
    }).status_code == 401


def test_remote_http_guard_allows_only_configured_identity_and_rejects_cross_origin_writes(monkeypatch):
    monkeypatch.setattr(settings, "remote_mode", True)
    monkeypatch.setattr(settings, "remote_allowed_users_value", "allowed@example.test")
    monkeypatch.setattr(settings, "remote_allowed_hosts_value", "contextiq.example-tailnet.ts.net")
    for table in (_REMOTE_REQUESTS, _REMOTE_UPLOADS, _REMOTE_JOBS):
        table.clear()
    client = TestClient(create_app(initialize_database=False))
    auth_headers = {
        "host": "contextiq.example-tailnet.ts.net",
        "tailscale-user-login": "allowed@example.test",
    }

    page = client.get("/", headers=auth_headers)
    assert page.status_code == 200
    assert "ContextIQ" in page.text
    for route in ("/app", "/app/documents", "/app/search", "/app/assistant", "/app/compare", "/app/knowledge", "/app/trends", "/app/research-gaps", "/app/insights"):
        refreshed = client.get(route, headers=auth_headers)
        assert refreshed.status_code == 200
        assert "<div id=\"root\"></div>" in refreshed.text
    rejected = client.post("/api/not-a-route", headers={**auth_headers, "origin": "https://attacker.example"}, json={})
    assert rejected.status_code == 403
    unknown_api = client.get("/api/not-a-route", headers=auth_headers)
    assert unknown_api.status_code == 404
    assert unknown_api.json()["detail"] == "API endpoint not found."
    oversized = client.post("/api/not-a-route", headers={**auth_headers, "origin": "https://contextiq.example-tailnet.ts.net", "content-length": str(1024 * 1024 + 1), "content-type": "application/json"}, content=b"{}")
    assert oversized.status_code == 413


def test_remote_configuration_rejects_wildcards(monkeypatch):
    monkeypatch.setattr(settings, "remote_mode", True)
    monkeypatch.setattr(settings, "remote_allowed_users_value", "*")
    monkeypatch.setattr(settings, "remote_allowed_hosts_value", "*.ts.net")
    try:
        create_app(initialize_database=False)
    except RuntimeError as error:
        assert "exact" in str(error).lower()
    else:
        raise AssertionError("Remote configuration must fail closed when wildcards are configured")


def test_remote_rate_limit_is_enforced_per_authorized_identity(monkeypatch):
    monkeypatch.setattr(settings, "remote_mode", True)
    monkeypatch.setattr(settings, "remote_allowed_users_value", "limited@example.test")
    monkeypatch.setattr(settings, "remote_allowed_hosts_value", "contextiq.example-tailnet.ts.net")
    monkeypatch.setattr(settings, "remote_max_requests_per_minute", 1)
    for table in (_REMOTE_REQUESTS, _REMOTE_UPLOADS, _REMOTE_JOBS):
        table.clear()
    client = TestClient(create_app(initialize_database=False))
    headers = {
        "host": "contextiq.example-tailnet.ts.net",
        "tailscale-user-login": "limited@example.test",
    }
    assert client.get("/", headers=headers).status_code == 200
    assert client.get("/app/search", headers=headers).status_code == 200
    assert client.get("/", headers=headers).status_code == 200
    assert client.get("/api/not-a-route", headers=headers).status_code == 404
    limited = client.get("/api/not-a-route", headers=headers)
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) >= 1
    assert limited.json()["detail"]["code"] == "rate_limited"
