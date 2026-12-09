from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


GapCategory = Literal[
    "methodological_gap",
    "dataset_evaluation_gap",
    "technology_integration_opportunity",
    "corpus_coverage_observation",
    "future_research_opportunity",
    "unresolved_research_question",
]


class ResearchGapAnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_ids: list[str] | None = Field(default=None, max_length=20)
    categories: list[GapCategory] | None = Field(default=None, max_length=6)
    maximum_candidates: int = Field(default=12, ge=1, le=20)
    minimum_evidence: int = Field(default=1, ge=1, le=5)
    include_llm_refinement: bool = False

    @field_validator("document_ids")
    @classmethod
    def validate_document_ids(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return value
        if len(set(value)) != len(value):
            raise ValueError("Choose each paper only once")
        if any(not item.strip() or len(item) > 36 for item in value):
            raise ValueError("Each document ID must contain 1 to 36 characters")
        return value

    @field_validator("categories")
    @classmethod
    def validate_categories(cls, value: list[GapCategory] | None) -> list[GapCategory] | None:
        if value is not None and len(set(value)) != len(value):
            raise ValueError("Choose each category only once")
        return value
