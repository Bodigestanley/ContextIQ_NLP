from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_serializer


class NLPAnalysisRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    analysis_id: str = Field(validation_alias="id")
    document_id: str
    status: str
    processing_version: str
    processed_text_preview: str
    statistics: dict[str, Any]
    tokenization: dict[str, Any]
    stop_words: dict[str, Any]
    stemming: dict[str, Any]
    lemmatization: dict[str, Any]
    keywords: list[dict[str, Any]]
    entities: list[dict[str, Any]]
    tfidf: dict[str, Any]
    abstract_analysis: dict[str, Any]
    metadata: dict[str, Any] = Field(default_factory=dict, validation_alias="extracted_metadata")
    technical_concepts: list[dict[str, Any]] = Field(default_factory=list)
    sections: list[dict[str, Any]] = Field(default_factory=list)
    entity_review: list[dict[str, Any]] = Field(default_factory=list)
    capabilities: dict[str, Any]
    warnings: list[str]
    error_message: str | None
    created_at: datetime
    processed_at: datetime | None
    updated_at: datetime

    @field_serializer("created_at", "processed_at", "updated_at")
    def serialize_utc(self, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


class CorpusTfidfRequest(BaseModel):
    document_ids: list[str] = Field(min_length=2, max_length=25)
    max_terms: int = Field(default=20, ge=1, le=100)

