from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.dashboard import DashboardOverviewResponse
from app.services.dashboard import build_dashboard_overview

router = APIRouter(prefix="/api/dashboard", tags=["research analytics dashboard"])


@router.get("/overview", response_model=DashboardOverviewResponse)
def dashboard_overview(
    matrix_limit: int = Query(default=20, ge=2, le=30),
    activity_limit: int = Query(default=20, ge=1, le=50),
    db: Session = Depends(get_db),
):
    """Read-only, bounded overview. No NLP, embedding, trend, or LLM jobs are started."""
    return build_dashboard_overview(db, matrix_limit=matrix_limit, activity_limit=activity_limit)
