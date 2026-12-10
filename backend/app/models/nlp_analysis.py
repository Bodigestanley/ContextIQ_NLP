from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Index, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base
from app.models.document import utc_now
from app.models.ownership import OwnedRecord


class NLPAnalysis(OwnedRecord, Base):
    __tablename__ = "nlp_analyses"
    __table_args__ = (
        UniqueConstraint("document_id", "processing_version", name="uq_nlp_document_version"),
        Index("ix_nlp_analyses_document_status", "document_id", "status"),
        Index("ix_nlp_analyses_processed_at", "processed_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="processing")
    processing_version: Mapped[str] = mapped_column(String(32), nullable=False)
    processed_text_preview: Mapped[str] = mapped_column(Text, nullable=False, default="")
    statistics: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    tokenization: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    stop_words: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    stemming: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    lemmatization: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    keywords: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    entities: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    tfidf: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    abstract_analysis: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    extracted_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    technical_concepts: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    sections: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    entity_review: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    capabilities: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    warnings: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)

    document: Mapped["Document"] = relationship("Document", back_populates="nlp_analyses")
