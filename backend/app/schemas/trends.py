from pydantic import BaseModel, ConfigDict, Field, field_validator


class TrendAnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_ids: list[str] | None = Field(default=None, max_length=20)
    topic_count: int | None = Field(default=None, ge=2, le=12)
    cluster_count: int | None = Field(default=None, ge=2, le=10)
    top_term_count: int = Field(default=10, ge=5, le=20)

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
