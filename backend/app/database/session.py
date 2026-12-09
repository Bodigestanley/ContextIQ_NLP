from pathlib import Path

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.core.config import BACKEND_DIR, settings


class Base(DeclarativeBase):
    pass


def _make_engine(url: str):
    if url.startswith("sqlite:"):
        if url in {"sqlite:///./storage/contextiq.db", "sqlite:///storage/contextiq.db"}:
            (BACKEND_DIR / "storage").mkdir(parents=True, exist_ok=True)
            url = f"sqlite:///{(BACKEND_DIR / 'storage' / 'contextiq.db').as_posix()}"
        elif url.startswith("sqlite:////"):
            Path(url.removeprefix("sqlite:////")).parent.mkdir(parents=True, exist_ok=True)
        return create_engine(url, connect_args={"check_same_thread": False}, future=True)
    return create_engine(url, future=True)


engine = _make_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db() -> None:
    from app.models.document import Document  # noqa: F401
    from app.models.comparison import PaperComparison  # noqa: F401
    from app.models.knowledge import KnowledgeRun  # noqa: F401
    from app.models.trends import TrendRun  # noqa: F401
    from app.models.research_gap import ResearchGapRun  # noqa: F401
    from app.models.assistant_chat import AssistantConversation, AssistantMessage  # noqa: F401
    from app.models.nlp_analysis import NLPAnalysis  # noqa: F401
    from app.models.semantic import SemanticChunk, SemanticIndexJob  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _migrate_nlp_v2_quality_fields()
    _migrate_assistant_chat_tables()
    from app.services.job_recovery import recover_stale_jobs
    from app.services.semantic.indexing import recover_interrupted_jobs

    with SessionLocal() as session:
        recover_stale_jobs(session)
        recover_interrupted_jobs(session)


def _migrate_nlp_v2_quality_fields(target_engine=None) -> None:
    """Additive, idempotent storage migration for Stage 11.2 analysis outputs."""
    target_engine = target_engine or engine
    if target_engine.dialect.name != "sqlite":
        return
    fields = {
        "extracted_metadata": "{}",
        "technical_concepts": "[]",
        "sections": "[]",
        "entity_review": "[]",
    }
    with target_engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE IF NOT EXISTS schema_migrations "
            "(migration_id VARCHAR(120) PRIMARY KEY, applied_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        ))
        if connection.execute(text(
            "SELECT 1 FROM schema_migrations WHERE migration_id = 'nlp_v2_quality_fields'"
        )).first():
            return
        columns = {column["name"] for column in inspect(connection).get_columns("nlp_analyses")}
        for name, default in fields.items():
            if name not in columns:
                connection.execute(text(
                    f"ALTER TABLE nlp_analyses ADD COLUMN {name} JSON NOT NULL DEFAULT '{default}'"
                ))
        connection.execute(text(
            "INSERT INTO schema_migrations (migration_id) VALUES ('nlp_v2_quality_fields')"
        ))


def _migrate_assistant_chat_tables(target_engine=None) -> None:
    """Record the additive assistant-chat tables created by SQLAlchemy metadata."""
    target_engine = target_engine or engine
    if target_engine.dialect.name != "sqlite":
        return
    with target_engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE IF NOT EXISTS schema_migrations "
            "(migration_id VARCHAR(120) PRIMARY KEY, applied_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        ))
        connection.execute(text(
            "INSERT OR IGNORE INTO schema_migrations (migration_id) VALUES ('assistant_local_conversations_v1')"
        ))
        connection.execute(text(
            "UPDATE assistant_messages SET status = 'interrupted', outcome = 'interrupted' "
            "WHERE role = 'user' AND status = 'processing'"
        ))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
