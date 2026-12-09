from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database.session import Base
from app.models.comparison import PaperComparison
from app.models.knowledge import KnowledgeRun
from app.models.research_gap import ResearchGapRun
from app.models.trends import TrendRun
from app.services.job_recovery import _utc, recover_stale_jobs


def test_recovery_fails_only_jobs_older_than_grace_and_preserves_history():
    engine = create_engine("sqlite://", future=True)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    now = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)

    with factory() as session:
        session.add_all([
            PaperComparison(id="old-comparison", document_ids=["p1", "p2"], source_fingerprints={}, status="processing", created_at=now - timedelta(hours=1)),
            PaperComparison(id="new-comparison", document_ids=["p1", "p2"], source_fingerprints={}, status="queued", created_at=now - timedelta(minutes=1)),
            KnowledgeRun(id="old-knowledge", document_ids=["p1"], source_fingerprints={}, options={}, status="processing", created_at=now - timedelta(hours=1), started_at=now - timedelta(minutes=45)),
            KnowledgeRun(id="new-knowledge", document_ids=["p1"], source_fingerprints={}, options={}, status="processing", created_at=now - timedelta(minutes=5), started_at=now - timedelta(minutes=4)),
            TrendRun(id="old-trends", document_ids=["p1"], source_fingerprints={}, options={}, status="queued", created_at=now - timedelta(hours=1)),
            TrendRun(id="completed-trends", document_ids=["p1"], source_fingerprints={}, options={}, status="completed", created_at=now - timedelta(hours=1), completed_at=now - timedelta(minutes=55)),
            ResearchGapRun(id="old-gaps", document_ids=["p1"], source_fingerprints={}, options={}, status="processing", created_at=now - timedelta(hours=1), started_at=now - timedelta(minutes=40)),
        ])
        session.commit()

        recovered = recover_stale_jobs(session, now=now)

        assert recovered == {
            "paper_comparisons": 1,
            "knowledge_runs": 1,
            "trend_runs": 1,
            "research_gap_runs": 1,
        }
        assert session.get(PaperComparison, "new-comparison").status == "queued"
        assert session.get(KnowledgeRun, "new-knowledge").status == "processing"
        assert session.get(TrendRun, "completed-trends").status == "completed"
        assert _utc(session.get(PaperComparison, "old-comparison").completed_at) == now
        assert session.get(ResearchGapRun, "old-gaps").error_message.startswith("Research-gap discovery stopped")

    engine.dispose()
