from pathlib import Path

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker, with_loader_criteria
from sqlalchemy import event
from fastapi import Request

from app.core.config import BACKEND_DIR, settings


class Base(DeclarativeBase):
    pass


def _make_engine(url: str):
    if url.startswith("sqlite:"):
        if settings.remote_mode:
            remote_db = BACKEND_DIR / "remote_demo" / "storage" / "contextiq_remote.db"
            remote_db.parent.mkdir(parents=True, exist_ok=True)
            url = f"sqlite:///{remote_db.as_posix()}"
        elif url in {"sqlite:///./storage/contextiq.db", "sqlite:///storage/contextiq.db"}:
            (BACKEND_DIR / "storage").mkdir(parents=True, exist_ok=True)
            url = f"sqlite:///{(BACKEND_DIR / 'storage' / 'contextiq.db').as_posix()}"
        elif url.startswith("sqlite:////"):
            Path(url.removeprefix("sqlite:////")).parent.mkdir(parents=True, exist_ok=True)
        return create_engine(url, connect_args={"check_same_thread": False}, future=True)
    return create_engine(url, future=True)


engine = _make_engine(settings.active_database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


@event.listens_for(Session, "do_orm_execute")
def _scope_remote_queries(execute_state):
    owner_id = execute_state.session.info.get("contextiq_owner_id")
    if owner_id and execute_state.is_orm_statement:
        from app.models.ownership import OwnedRecord
        execute_state.statement = execute_state.statement.options(
            with_loader_criteria(
                OwnedRecord,
                lambda row: row.owner_id == owner_id,
                include_aliases=True,
            )
        )


@event.listens_for(Session, "before_flush")
def _enforce_remote_ownership(session, _flush_context, _instances):
    owner_id = session.info.get("contextiq_owner_id")
    if not owner_id:
        return
    from app.models.ownership import OwnedRecord
    for row in session.new:
        if isinstance(row, OwnedRecord):
            row.owner_id = owner_id
    for row in (*session.dirty, *session.deleted):
        if isinstance(row, OwnedRecord) and row.owner_id != owner_id:
            raise PermissionError("A remote session cannot modify another user's record")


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
    _migrate_remote_ownership_columns()
    _migrate_nlp_v2_quality_fields()
    _migrate_assistant_chat_tables()
    from app.services.job_recovery import recover_stale_jobs
    from app.services.semantic.indexing import recover_interrupted_jobs

    with SessionLocal() as session:
        recover_stale_jobs(session)
        recover_interrupted_jobs(session)


def _migrate_remote_ownership_columns(target_engine=None) -> None:
    """Add ownership columns without changing or copying existing local records."""
    target_engine = target_engine or engine
    if target_engine.dialect.name != "sqlite":
        return
    with target_engine.begin() as connection:
        for table in Base.metadata.sorted_tables:
            if "owner_id" not in table.columns:
                continue
            names = {column["name"] for column in inspect(connection).get_columns(table.name)}
            if "owner_id" not in names:
                connection.execute(text(
                    f"ALTER TABLE {table.name} ADD COLUMN owner_id VARCHAR(255) NOT NULL DEFAULT 'local'"
                ))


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


def get_db(request: Request):
    db = SessionLocal()
    if settings.remote_mode and request is not None:
        db.info["contextiq_owner_id"] = request.state.contextiq_owner_id
    try:
        yield db
    finally:
        db.close()
