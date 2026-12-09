from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AssistantChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    document_ids: list[str] | None = Field(default=None, max_length=100)
    top_k: int = Field(default=5, ge=1, le=20)
    minimum_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)
    conversation_id: str | None = Field(default=None, min_length=36, max_length=36)
    client_message_id: str | None = Field(default=None, min_length=1, max_length=80)

    @field_validator("question")
    @classmethod
    def clean_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must contain non-whitespace text")
        return value

    @field_validator("document_ids")
    @classmethod
    def unique_document_ids(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and len(set(value)) != len(value):
            raise ValueError("document_ids must not contain duplicates")
        if value is not None and any(not item.strip() or len(item) > 36 for item in value):
            raise ValueError("Each document ID must contain 1 to 36 characters")
        return value


class AssistantCitation(BaseModel):
    citation_id: str
    source_ref: str | None = Field(default=None, exclude=True)
    document_id: str
    document_title: str
    chunk_id: str
    page_start: int | None
    page_end: int | None
    supporting_passage: str


class AssistantScope(BaseModel):
    mode: Literal["named_papers", "selected_papers", "all_indexed_papers", "empty"]
    document_ids: list[str] = Field(default_factory=list)
    document_titles: list[str] = Field(default_factory=list)


class AssistantChatResponse(BaseModel):
    answer: str
    response_strategy: str = "retrieval_grounded"
    answer_type: Literal["generated", "extractive", "evidence_fallback", "insufficient_evidence", "validation_failure"] = "generated"
    effective_scope: AssistantScope
    citations: list[AssistantCitation]
    evidence_previews: list[AssistantCitation] = Field(default_factory=list)
    retrieved_passage_count: int
    model_name: str
    retrieval_time_ms: float
    context_construction_time_ms: float = 0.0
    generation_time_ms: float
    validation_time_ms: float = 0.0
    total_time_ms: float = 0.0
    model_metrics: list[dict[str, Any]] = Field(default_factory=list)
    retrieval_metrics: dict[str, float] = Field(default_factory=dict)
    failure_category: str | None = None
    grounding_status: Literal["citation_links_validated", "insufficient_evidence"]
    insufficient_evidence: bool


class AssistantStatus(BaseModel):
    ollama_available: bool
    ollama_state: Literal["connected", "offline", "unreachable"] = "offline"
    configured_model: str
    model_available: bool
    installed_models: list[str]
    semantic_model_cached: bool
    indexed_document_count: int
    semantic_retrieval_available: bool
    rag_available: bool
    message: str


class AssistantModels(BaseModel):
    configured_model: str
    available: bool
    models: list[str]
    message: str


class GroundedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=1200)
    citation_ids: list[str] = Field(min_length=1, max_length=8)

    @field_validator("text")
    @classmethod
    def clean_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Claim text cannot be blank")
        return value

    @field_validator("citation_ids")
    @classmethod
    def unique_citations(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("Citation IDs must be unique within a claim")
        return value


class GroundedModelOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    insufficient_evidence: bool
    claims: list[GroundedClaim] = Field(default_factory=list, max_length=12)
    explanation: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def validate_evidence_state(self):
        if self.insufficient_evidence and self.claims:
            raise ValueError("An insufficient-evidence response cannot contain factual claims")
        if not self.insufficient_evidence and not self.claims:
            raise ValueError("An answer must contain at least one cited claim")
        return self
