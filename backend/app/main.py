import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.encoders import jsonable_encoder

from app.api.documents import router as documents_router
from app.api.assistant import router as assistant_router
from app.api.health import router as health_router
from app.api.nlp import router as nlp_router
from app.api.semantic import router as semantic_router
from app.api.comparisons import router as comparisons_router
from app.api.knowledge import router as knowledge_router
from app.api.trends import router as trends_router
from app.api.research_gaps import router as research_gaps_router
from app.api.dashboard import router as dashboard_router
from app.core.config import settings
from app.database.session import init_db

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("contextiq")
_REMOTE_REQUESTS: dict[str, list[float]] = {}
_REMOTE_UPLOADS: dict[str, list[float]] = {}
_REMOTE_JOBS: dict[str, list[float]] = {}
_REMOTE_ACTIVE_REQUESTS = 0
_REMOTE_ACTIVE_LOCK = threading.Lock()


def _remote_configuration_error() -> str | None:
    if not settings.remote_mode:
        return None
    if not settings.remote_allowed_users:
        return "CONTEXTIQ_REMOTE_ALLOWED_USERS must contain at least one exact account email."
    if not settings.remote_allowed_hosts or any("*" in host or not host.endswith(".ts.net") for host in settings.remote_allowed_hosts):
        return "CONTEXTIQ_REMOTE_ALLOWED_HOSTS must contain exact Tailscale HTTPS hostnames ending in .ts.net."
    if any("@" not in email or email in {"*", "all"} for email in settings.remote_allowed_users):
        return "Remote authorization requires exact email identities; wildcard entries are forbidden."
    if settings.max_upload_size_mb < 1 or settings.max_upload_size_mb > 25:
        return "Remote upload limit must be between 1 and 25 MB."
    return None


def _allow_rate(table: dict[str, list[float]], key: str, maximum: int, period: int = 60) -> bool:
    now = time.monotonic()
    # Expire old identities too, so the in-memory limiter stays bounded over time.
    for old_key in list(table):
        if old_key != key and (not table[old_key] or now - table[old_key][-1] >= max(period, 3600)):
            table.pop(old_key, None)
    recent = [stamp for stamp in table.get(key, []) if now - stamp < period]
    if len(recent) >= maximum:
        table[key] = recent
        return False
    recent.append(now)
    table[key] = recent
    return True


def _retry_after(table: dict[str, list[float]], key: str, period: int = 60) -> int:
    recent = table.get(key, [])
    return max(1, int(period - (time.monotonic() - recent[0]))) if recent else 1


def create_app(initialize_database: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if initialize_database:
            settings.upload_dir.mkdir(parents=True, exist_ok=True)
            settings.extracted_text_dir.mkdir(parents=True, exist_ok=True)
            init_db()
        yield

    application = FastAPI(
        title=settings.application_name,
        version=settings.version,
        description="Local-first research document storage and PDF text extraction API.",
        docs_url=None if settings.remote_mode else "/docs",
        redoc_url=None if settings.remote_mode else "/redoc",
        openapi_url=None if settings.remote_mode else "/openapi.json",
        lifespan=lifespan,
    )
    configuration_error = _remote_configuration_error()
    if configuration_error:
        raise RuntimeError(configuration_error)
    if not settings.remote_mode:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Content-Type", "Authorization"],
        )

    @application.middleware("http")
    async def remote_access_guard(request: Request, call_next):
        if not settings.remote_mode:
            return await call_next(request)
        host = request.headers.get("host", "").split(":", 1)[0].lower()
        if host not in settings.remote_allowed_hosts:
            return JSONResponse(status_code=421, content={"detail": "This host is not authorized."})
        identity = request.headers.get("tailscale-user-login", "").strip().lower()
        if identity not in settings.remote_allowed_users:
            return JSONResponse(status_code=401, content={"detail": "Access is limited to authorized demonstration users."})
        request.state.contextiq_owner_id = identity
        path = request.url.path
        is_static = request.method in {"GET", "HEAD"} and not path.startswith("/api/")
        is_status = path in {"/api/health", "/api/assistant/status", "/api/assistant/models", "/api/assistant/health", "/api/semantic/model-status"}
        is_write = request.method in {"POST", "PUT", "PATCH", "DELETE"}
        bucket = "static" if is_static else "status" if is_status else "write" if is_write else "read"
        limit = {"static": 300, "status": 120, "read": settings.remote_max_requests_per_minute, "write": 30}[bucket]
        bucket_key = f"{identity}:{bucket}"
        if not _allow_rate(_REMOTE_REQUESTS, bucket_key, limit):
            retry = _retry_after(_REMOTE_REQUESTS, bucket_key)
            logger.warning("remote_request_throttled category=%s retry_after=%s", bucket, retry)
            return JSONResponse(status_code=429, headers={"Retry-After": str(retry)}, content={"detail": {"code": "rate_limited", "message": "Too many requests. Your saved workspace is unchanged; please wait before retrying.", "retry_after": retry}})
        if is_write:
            origin = request.headers.get("origin")
            expected_origin = f"https://{host}"
            if origin != expected_origin:
                return JSONResponse(status_code=403, content={"detail": "Cross-origin write requests are not allowed."})
        if is_write:
            content_length = request.headers.get("content-length")
            max_body = settings.max_upload_size_bytes + 1024 * 1024 if request.url.path.endswith("/upload") else 1024 * 1024
            if content_length:
                try:
                    if int(content_length) > max_body:
                        return JSONResponse(status_code=413, content={"detail": "Request body exceeds the configured limit."})
                except ValueError:
                    return JSONResponse(status_code=400, content={"detail": "Invalid request size."})
            if path.endswith("/upload") and not _allow_rate(_REMOTE_UPLOADS, identity, 5, 3600):
                retry = _retry_after(_REMOTE_UPLOADS, identity, 3600)
                return JSONResponse(status_code=429, headers={"Retry-After": str(retry)}, content={"detail": {"code": "rate_limited", "message": "Upload limit reached. Try again later.", "retry_after": retry}})
            if request.url.path in {"/api/nlp/corpus/tfidf", "/api/assistant/chat", "/api/semantic/search", "/api/comparisons", "/api/knowledge/extract"} or request.url.path.endswith("/analyze") or "/semantic/index/" in request.url.path:
                if not _allow_rate(_REMOTE_JOBS, identity, 4, 60):
                    retry = _retry_after(_REMOTE_JOBS, identity)
                    return JSONResponse(status_code=429, headers={"Retry-After": str(retry)}, content={"detail": {"code": "rate_limited", "message": "Local processing is busy. Wait before starting another operation.", "retry_after": retry}})
        global _REMOTE_ACTIVE_REQUESTS
        counted = not is_static
        if counted:
            with _REMOTE_ACTIVE_LOCK:
                if _REMOTE_ACTIVE_REQUESTS >= 4:
                    return JSONResponse(status_code=429, headers={"Retry-After": "5"}, content={"detail": {"code": "rate_limited", "message": "The local demonstration host is busy. Retry shortly.", "retry_after": 5}})
                _REMOTE_ACTIVE_REQUESTS += 1
        try:
            if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
                body = bytearray()
                async for chunk in request.stream():
                    body.extend(chunk)
                    if len(body) > max_body:
                        return JSONResponse(status_code=413, content={"detail": "Request body exceeds the configured limit."})
                cached_body = bytes(body)
                request._body = cached_body

                async def replay_body():
                    return {"type": "http.request", "body": cached_body, "more_body": False}

                request._receive = replay_body
            response = await call_next(request)
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Referrer-Policy"] = "no-referrer"
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["Cache-Control"] = "no-store" if request.url.path.startswith("/api/") else "no-cache"
            return response
        finally:
            if counted:
                with _REMOTE_ACTIVE_LOCK:
                    _REMOTE_ACTIVE_REQUESTS -= 1
    application.include_router(health_router)
    application.include_router(documents_router)
    application.include_router(nlp_router)
    application.include_router(semantic_router)
    application.include_router(assistant_router)
    application.include_router(comparisons_router)
    application.include_router(knowledge_router)
    application.include_router(trends_router)
    application.include_router(research_gaps_router)
    application.include_router(dashboard_router)

    if settings.remote_mode:
        frontend_dist = Path(__file__).resolve().parents[2] / "dist"
        if not (frontend_dist / "index.html").is_file():
            raise RuntimeError(f"Remote mode requires the production frontend build at {frontend_dist}")

        async def api_not_found(_: Request):
            return JSONResponse(status_code=404, content={"detail": "API endpoint not found."})

        async def frontend_route(path: str = ""):
            root = frontend_dist.resolve()
            candidate = (root / path).resolve()
            try:
                candidate.relative_to(root)
            except ValueError:
                return JSONResponse(status_code=404, content={"detail": "Not found."})
            if candidate.is_file():
                return FileResponse(candidate)
            if Path(path).suffix:
                return JSONResponse(status_code=404, content={"detail": "Not found."})
            return FileResponse(root / "index.html")

        application.add_route("/api/{path:path}", api_not_found, methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
        application.add_api_route("/", frontend_route, methods=["GET"], include_in_schema=False)
        application.add_api_route("/{path:path}", frontend_route, methods=["GET"], include_in_schema=False)

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(_: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content=jsonable_encoder({"detail": "Request validation failed", "errors": exc.errors()}))

    @application.exception_handler(Exception)
    async def unexpected_error_handler(_: Request, exc: Exception):
        logger.exception("Unhandled API exception", exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": "An unexpected server error occurred"})

    return application


app = create_app()
