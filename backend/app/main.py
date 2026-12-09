import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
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
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )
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

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(_: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content=jsonable_encoder({"detail": "Request validation failed", "errors": exc.errors()}))

    @application.exception_handler(Exception)
    async def unexpected_error_handler(_: Request, exc: Exception):
        logger.exception("Unhandled API exception", exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": "An unexpected server error occurred"})

    return application


app = create_app()
