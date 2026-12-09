from fastapi import APIRouter
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.session import get_db
from fastapi import Depends

router = APIRouter(tags=["health"])


@router.get("/api/health")
def health(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        connected = True
    except Exception:
        connected = False
    return {
        "application": settings.application_name,
        "status": "healthy" if connected else "degraded",
        "database": "connected" if connected else "disconnected",
        "version": settings.version,
    }
