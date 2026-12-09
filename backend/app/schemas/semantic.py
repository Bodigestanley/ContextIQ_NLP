from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


IndexState = Literal["pending", "indexing", "indexed", "failed", "not_indexed"]


class SemanticIndexRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    document_id: str
    status: IndexState
    embedding_model: str
    chunk_count: int = 0
    error_message: str | None = None
    created_at: datetime | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None


class SemanticChunkRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    chunk_id: str
    document_id: str
    chunk_index: int
    page_start: int | None
    page_end: int | None
    chunk_text: str
    token_count: int
    embedding_model: str
    embedding_dimension: int
    embedding_status: str
    created_at: datetime


class SemanticChunksRead(BaseModel):
    document_id: str
    status: IndexState
    total: int
    offset: int
    limit: int
    items: list[SemanticChunkRead]


class SemanticSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=50)
    document_ids: list[str] | None = Field(default=None, max_length=100)
    minimum_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)

    @field_validator("query")
    @classmethod
    def clean_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Query must contain non-whitespace text")
        return value

    @field_validator("document_ids")
    @classmethod
    def unique_document_ids(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and len(set(value)) != len(value):
            raise ValueError("document_ids must not contain duplicates")
        if value is not None and any(not item.strip() or len(item) > 36 for item in value):
            raise ValueError("Each document ID must contain 1 to 36 characters")
        return value


class SemanticSearchResult(BaseModel):
    document_id: str
    document_title: str
    chunk_id: str
    chunk_index: int
    retrieved_text: str
    page_start: int | None
    page_end: int | None
    similarity_score: float


class SemanticSearchResponse(BaseModel):
    query: str
    result_count: int
    duration_ms: float
    embedding_model: str
    minimum_similarity: float
    score_description: str = "Cosine semantic similarity, not a probability or scientific confidence score."
    results: list[SemanticSearchResult]


class SemanticModelStatus(BaseModel):
    model: str
    cached: bool
    state: Literal["available", "not_downloaded"]
    message: str


class SemanticIndexRequestResponse(BaseModel):
    document_id: str
    status: IndexState
    embedding_model: str
    chunk_count: int
    message: str
