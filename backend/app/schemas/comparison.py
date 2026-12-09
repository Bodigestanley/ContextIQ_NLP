from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ComparisonCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_ids: list[str] = Field(min_length=2, max_length=5)
    include_ai_synthesis: bool = True

    @field_validator("document_ids")
    @classmethod
    def unique_ids(cls, value):
        if len(set(value)) != len(value):
            raise ValueError("Choose each paper only once")
        if any(not item.strip() or len(item) > 36 for item in value):
            raise ValueError("Each document ID must contain 1 to 36 characters")
        return value


class ComparisonCandidate(BaseModel):
    document_id: str
    title: str
    authors: str | None = None
    year: str | None = None
    page_count: int
    eligible: bool
    reason: str | None = None


class ComparisonEvidence(BaseModel):
    evidence_id: str
    document_id: str
    title: str
    chunk_id: str
    page_start: int | None
    page_end: int | None
    passage: str


class ComparisonClaim(BaseModel):
    dimension: Literal["problem", "objectives", "research_questions", "methodology", "algorithms", "datasets", "evaluation", "findings", "metrics", "conclusions", "limitations", "future_work"]
    relation: Literal["similarity", "difference", "paper_specific"]
    statement: str = Field(min_length=1, max_length=1200)
    claim_kind: Literal["explicit", "interpretation"]
    evidence_ids: list[str] = Field(min_length=1, max_length=8)


class ComparisonResult(BaseModel):
    comparison_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    created_at: str
    completed_at: str | None = None
    error_message: str | None = None
    papers: list[dict] = Field(default_factory=list)
    pairwise_similarity: list[dict] = Field(default_factory=list)
    shared_keywords: list[str] = Field(default_factory=list)
    unique_keywords: dict[str, list[str]] = Field(default_factory=dict)
    claims: list[ComparisonClaim] = Field(default_factory=list)
    evidence: list[ComparisonEvidence] = Field(default_factory=list)
    missing_fields: list[dict] = Field(default_factory=list)
