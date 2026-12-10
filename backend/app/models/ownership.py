from sqlalchemy import String
from sqlalchemy.orm import Mapped, declared_attr, mapped_column


class OwnedRecord:
    """Mixin for every record that can contain user or document-derived data."""

    @declared_attr
    def owner_id(cls) -> Mapped[str]:
        return mapped_column(String(255), nullable=False, default="local", index=True)
