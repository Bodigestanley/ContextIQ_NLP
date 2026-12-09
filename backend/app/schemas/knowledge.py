from pydantic import BaseModel, ConfigDict, Field, field_validator


class KnowledgeExtractRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_ids: list[str] | None = Field(default=None, max_length=20)
    minimum_document_frequency: int = Field(default=1, ge=1, le=20)
    maximum_concepts: int = Field(default=100, ge=10, le=200)
    include_llm_findings: bool = False

    @field_validator("document_ids")
    @classmethod
    def validate_document_ids(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if len(set(value)) != len(value):
            raise ValueError("Choose each paper only once")
        if any(not item.strip() or len(item) > 36 for item in value):
            raise ValueError("Each document ID must contain 1 to 36 characters")
        return value

