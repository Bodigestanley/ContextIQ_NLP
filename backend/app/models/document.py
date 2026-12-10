from datetime import datetime, timezone
import json

from sqlalchemy import CheckConstraint, DateTime, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base
from app.models.ownership import OwnedRecord


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Document(OwnedRecord, Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("file_size > 0", name="ck_documents_file_size_positive"),
        CheckConstraint("page_count >= 0", name="ck_documents_page_count_nonnegative"),
        Index("ix_documents_created_at", "created_at"),
        Index("ix_documents_category", "category"),
        Index("ix_documents_processing_status", "processing_status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_filename: Mapped[str] = mapped_column(String(80), unique=True, nullable=False)
    file_path: Mapped[str] = mapped_column(String(500), nullable=False)
    extracted_text_path: Mapped[str] = mapped_column(String(500), nullable=False)
    file_size: Mapped[int] = mapped_column(Integer, nullable=False)
    file_type: Mapped[str] = mapped_column(String(100), nullable=False, default="application/pdf")
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    extracted_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    abstract: Mapped[str | None] = mapped_column(Text, nullable=True)
    category: Mapped[str | None] = mapped_column(String(120), nullable=True)
    upload_status: Mapped[str] = mapped_column(String(30), nullable=False, default="completed")
    processing_status: Mapped[str] = mapped_column(String(30), nullable=False)
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)
    nlp_analyses: Mapped[list["NLPAnalysis"]] = relationship(
        "NLPAnalysis", back_populates="document", cascade="all, delete-orphan"
    )
    semantic_chunks: Mapped[list["SemanticChunk"]] = relationship(
        "SemanticChunk", back_populates="document", cascade="all, delete-orphan"
    )
    semantic_index: Mapped["SemanticIndexJob | None"] = relationship(
        "SemanticIndexJob", back_populates="document", cascade="all, delete-orphan", uselist=False
    )

    @property
    def has_extracted_text(self) -> bool:
        return bool(self.extracted_text and self.extracted_text.strip())

    @property
    def metadata_dict(self) -> dict:
        if not self.metadata_json:
            return {}
        try:
            value = json.loads(self.metadata_json)
            return value if isinstance(value, dict) else {}
        except (TypeError, json.JSONDecodeError):
            return {}
