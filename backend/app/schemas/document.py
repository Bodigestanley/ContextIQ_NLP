from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_serializer


class DocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    original_filename: str
    stored_filename: str
    file_size: int
    file_type: str
    page_count: int
    abstract: str | None
    category: str | None
    upload_status: str
    processing_status: str
    has_extracted_text: bool
    metadata: dict[str, Any] = Field(default_factory=dict, validation_alias="metadata_dict")
    created_at: datetime
    updated_at: datetime

    @field_serializer("created_at", "updated_at")
    def serialize_utc(self, value: datetime) -> datetime:
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


class DocumentList(BaseModel):
    items: list[DocumentRead]
    total: int
    offset: int
    limit: int


class DocumentStats(BaseModel):
    total_documents: int
    processed_documents: int
    awaiting_extraction: int
    extraction_errors: int
    no_text_documents: int
    nlp_completed: int
    nlp_completed_with_warnings: int
    nlp_processing: int
    nlp_failed: int
    recent_documents: list[DocumentRead]


class ExtractedPage(BaseModel):
    page_number: int
    text: str


class ExtractedTextRead(BaseModel):
    document_id: str
    page_count: int
    text_available: bool
    message: str | None = None
    pages: list[ExtractedPage]
    offset: int
    limit: int
