import httpx
import pytest

from app.core.config import settings
from app.services import ollama


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self.payload = payload or {}

    def json(self):
        return self.payload


def test_lists_installed_models(monkeypatch):
    monkeypatch.setattr(ollama.httpx, "get", lambda *args, **kwargs: FakeResponse(payload={"models": [{"name": "qwen2.5:3b"}, {"model": "other:latest"}]}))
    assert ollama.list_models() == ["other:latest", "qwen2.5:3b"]


def test_unavailable_ollama_is_reported_without_leaking_base_url(monkeypatch):
    def fail(*args, **kwargs):
        raise httpx.ConnectError("refused", request=httpx.Request("GET", "http://127.0.0.1:11434/api/tags"))

    monkeypatch.setattr(ollama.httpx, "get", fail)
    with pytest.raises(ollama.OllamaUnavailable, match="not running"):
        ollama.list_models()


def test_nonlocal_ollama_url_is_rejected_before_network_call(monkeypatch):
    monkeypatch.setattr(settings, "ollama_base_url", "https://example.com")
    monkeypatch.setattr(ollama.httpx, "get", lambda *args, **kwargs: pytest.fail("External requests are prohibited"))
    with pytest.raises(ollama.OllamaUnavailable, match="loopback"):
        ollama.list_models()


def test_generate_is_non_streaming_and_cpu_bounded(monkeypatch):
    calls = {}
    monkeypatch.setattr(ollama, "list_models", lambda: ["qwen2.5:3b"])

    def post(url, **kwargs):
        calls.update(kwargs)
        return FakeResponse(payload={"response": '{"insufficient_evidence":true,"claims":[],"explanation":""}'})

    monkeypatch.setattr(ollama.httpx, "post", post)
    response, elapsed = ollama.generate("system", "prompt")
    assert '"insufficient_evidence"' in response
    assert elapsed >= 0
    assert calls["json"]["stream"] is False
    assert calls["json"]["model"] == "qwen2.5:3b"
    assert calls["json"]["format"]["type"] == "object"
    assert calls["json"]["options"]["num_predict"] <= 2048
    assert calls["json"]["options"]["num_gpu"] == 0
    assert calls["json"]["options"]["temperature"] == 0
    assert calls["json"]["options"]["seed"] == 17


def test_missing_model_and_generation_timeout(monkeypatch):
    monkeypatch.setattr(ollama, "list_models", lambda: [])
    with pytest.raises(ollama.OllamaModelMissing):
        ollama.generate("system", "prompt")

    monkeypatch.setattr(ollama, "list_models", lambda: ["qwen2.5:3b"])

    def timeout(*args, **kwargs):
        raise httpx.ReadTimeout("timeout", request=httpx.Request("POST", "http://localhost/api/generate"))

    monkeypatch.setattr(ollama.httpx, "post", timeout)
    with pytest.raises(ollama.OllamaTimeout):
        ollama.generate("system", "prompt")
