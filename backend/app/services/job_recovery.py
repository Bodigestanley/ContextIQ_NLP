from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.comparison import PaperComparison
from app.models.document import utc_now
from app.models.knowledge import KnowledgeRun
from app.models.research_gap import ResearchGapRun
from app.models.trends import TrendRun


# These CPU jobs normally finish in seconds or a few minutes. The grace period avoids
# treating a recently queued job in another live local server as abandoned during reload.
ORPHAN_JOB_GRACE = timedelta(minutes=30)

_RECOVERY_MESSAGES = {
    PaperComparison: "Comparison stopped before completion. Start a new comparison to continue.",
    KnowledgeRun: "Knowledge extraction stopped before completion. Start a new run to continue.",
    TrendRun: "Topic and trend analysis stopped before completion. Start a new run to continue.",
    ResearchGapRun: "Research-gap discovery stopped before completion. Start a new run to continue.",
}


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def recover_stale_jobs(session: Session, *, now: datetime | None = None, grace: timedelta = ORPHAN_JOB_GRACE) -> dict[str, int]:
    """Fail only persisted analysis jobs whose last persisted start is beyond the grace period."""
    current = _utc(now or utc_now())
    threshold = current - grace
    recovered: dict[str, int] = {}
    for model, active_statuses in (
        (PaperComparison, ("queued", "processing")),
        (KnowledgeRun, ("queued", "processing")),
        (TrendRun, ("queued", "processing")),
        (ResearchGapRun, ("queued", "processing")),
    ):
        count = 0
        rows = session.scalars(select(model).where(model.status.in_(active_statuses))).all()
        for row in rows:
            persisted_at = getattr(row, "started_at", None) or row.created_at
            if not persisted_at or _utc(persisted_at) > threshold:
                continue
            row.status = "failed"
            row.error_message = _RECOVERY_MESSAGES[model]
            row.completed_at = current
            count += 1
        recovered[model.__tablename__] = count
    if any(recovered.values()):
        session.commit()
    return recovered
