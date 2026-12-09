from __future__ import annotations

import logging
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from app.core.config import settings
from app.schemas.assistant import GroundedModelOutput

logger = logging.getLogger("contextiq.ollama")


class OllamaUnavailable(RuntimeError):
    pass


class OllamaModelMissing(RuntimeError):
    pass


class OllamaTimeout(RuntimeError):
    pass


class OllamaInvalidResponse(RuntimeError):
    pass


class OllamaGenerationFailed(RuntimeError):
    pass


def _local_base_url() -> str:
    url = urlparse(settings.ollama_base_url)
    if url.scheme not in {"http", "https"} or url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise OllamaUnavailable("OLLAMA_BASE_URL must point to a local loopback Ollama service.")
    return settings.ollama_base_url.rstrip("/")


def list_models() -> list[str]:
    base_url = _local_base_url()
    try:
        response = httpx.get(
            f"{base_url}/api/tags",
            timeout=max(0.1, settings.ollama_connect_timeout),
        )
    except httpx.TimeoutException as exc:
        raise OllamaTimeout("Ollama status check timed out; its availability and installed models are unknown.") from exc
    except httpx.HTTPError as exc:
        raise OllamaUnavailable("Ollama is not running. Start the local Ollama service and retry.") from exc
    if response.status_code >= 500:
        raise OllamaUnavailable("Ollama is not ready. Check the local Ollama service and retry.")
    if response.status_code >= 400:
        raise OllamaUnavailable("The local Ollama API returned an unexpected status.")
    try:
        payload = response.json()
        models = payload.get("models", [])
        names = [str(item.get("name", item.get("model", ""))) for item in models if isinstance(item, dict)]
        return sorted({name for name in names if name})
    except (ValueError, AttributeError, TypeError) as exc:
        raise OllamaInvalidResponse("Ollama returned an invalid model list.") from exc


def ollama_status() -> dict[str, Any]:
    try:
        models = list_models()
    except OllamaTimeout as exc:
        return {"available": False, "models": [], "message": str(exc), "state": "unreachable"}
    except OllamaUnavailable as exc:
        return {"available": False, "models": [], "message": str(exc), "state": "offline"}
    except OllamaInvalidResponse as exc:
        return {"available": False, "models": [], "message": str(exc), "state": "unreachable"}
    found = settings.ollama_model in models
    return {
        "available": True,
        "models": models,
        "state": "connected",
        "message": "Ollama is connected." if found else "Ollama is running, but the configured model is not installed. Follow the local setup instructions to pull it.",
    }


def generate(system_prompt: str, prompt: str, *, output_schema: dict | None = None, max_output_tokens: int | None = None) -> tuple[str, float]:
    """Compatibility wrapper for existing local Ollama callers."""
    answer, wall_ms, _ = generate_detailed(system_prompt, prompt, output_schema=output_schema, max_output_tokens=max_output_tokens)
    return answer, wall_ms


def generate_detailed(system_prompt: str, prompt: str, *, output_schema: dict | None = None, max_output_tokens: int | None = None) -> tuple[str, float, dict[str, Any]]:
    """Perform bounded local generation and retain Ollama's non-sensitive timing counters."""
    models = list_models()
    if settings.ollama_model not in models:
        raise OllamaModelMissing(
            f"The configured Ollama model '{settings.ollama_model}' is not installed. Pull it locally, then retry."
        )

    timeout = httpx.Timeout(max(1.0, settings.ollama_timeout), connect=max(0.1, settings.ollama_connect_timeout))
    started = time.perf_counter()
    try:
        response = httpx.post(
            f"{_local_base_url()}/api/generate",
            json={
                "model": settings.ollama_model,
                "system": system_prompt,
                "prompt": prompt,
                "stream": False,
                "format": output_schema or GroundedModelOutput.model_json_schema(),
                "options": {
                    "temperature": 0,
                    "seed": 17,
                    "num_gpu": 0,
                    "num_ctx": max(1024, settings.rag_context_window_tokens),
                    "num_predict": max(1, min(max_output_tokens if max_output_tokens is not None else settings.rag_max_output_tokens, 2048)),
                },
            },
            timeout=timeout,
        )
    except httpx.TimeoutException as exc:
        logger.warning("Ollama generation timed out")
        raise OllamaTimeout("Local model generation timed out. Try a shorter question or retry later.") from exc
    except httpx.HTTPError as exc:
        logger.warning("Ollama generation transport failed (%s)", type(exc).__name__)
        raise OllamaUnavailable("The local Ollama service could not complete the generation request.") from exc

    if response.status_code == 404:
        raise OllamaModelMissing(
            f"The configured Ollama model '{settings.ollama_model}' is not installed. Pull it locally, then retry."
        )
    if response.status_code >= 400:
        # Do not return the upstream body: it can contain local details.
        logger.warning("Ollama generation returned HTTP %s", response.status_code)
        raise OllamaGenerationFailed("The local model could not complete generation. Retry or check the backend logs.")
    try:
        payload = response.json()
        answer = payload.get("response")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("response field is empty")
        generation_ms = (time.perf_counter() - started) * 1000
        wall_ms = max(0.0, generation_ms)
        raw_metrics = {
            "total_duration_ms": payload.get("total_duration"),
            "load_duration_ms": payload.get("load_duration"),
            "prompt_eval_count": payload.get("prompt_eval_count"),
            "prompt_eval_duration_ms": payload.get("prompt_eval_duration"),
            "eval_count": payload.get("eval_count"),
            "eval_duration_ms": payload.get("eval_duration"),
        }
        metrics: dict[str, Any] = {"wall_time_ms": round(wall_ms, 2), "prompt_characters": len(system_prompt) + len(prompt)}
        for key, value in raw_metrics.items():
            if isinstance(value, (int, float)) and value >= 0:
                if key.endswith("_duration_ms"):
                    metrics[key] = round(value / 1_000_000, 2)
                else:
                    metrics[key] = int(value)
        if metrics.get("eval_count") and metrics.get("eval_duration_ms"):
            metrics["decode_tokens_per_second"] = round(metrics["eval_count"] / (metrics["eval_duration_ms"] / 1000), 2)
        logger.info(
            "Ollama generation metrics: wall_ms=%.2f load_ms=%s prompt_tokens=%s prompt_eval_ms=%s output_tokens=%s eval_ms=%s",
            wall_ms, metrics.get("load_duration_ms"), metrics.get("prompt_eval_count"),
            metrics.get("prompt_eval_duration_ms"), metrics.get("eval_count"), metrics.get("eval_duration_ms"),
        )
        return answer.strip(), wall_ms, metrics
    except (ValueError, TypeError, AttributeError) as exc:
        raise OllamaInvalidResponse("Ollama returned a malformed generation response.") from exc
