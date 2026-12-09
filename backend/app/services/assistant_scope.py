from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

from app.models.document import Document


_TITLE_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "by", "for", "from", "in", "into",
    "is", "of", "on", "or", "the", "to", "with", "paper", "study",
    "research", "approach", "system", "method", "methods", "technology",
    "technologies", "model", "models", "analysis", "survey", "review",
}
_MULTI_PAPER_QUERY = re.compile(r"\b(?:compare|comparison|differ|difference|between|across|both papers|each paper)\b", re.I)


@dataclass(frozen=True)
class EffectiveScope:
    mode: str
    document_ids: tuple[str, ...]
    document_titles: tuple[str, ...]
    explicitly_named: bool


class ScopeResolutionError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def normalize_title(value: str) -> str:
    value = unicodedata.normalize("NFKD", value or "")
    value = "".join(
        character if ord(character) < 128 else "" if unicodedata.category(character) == "Mn" else " "
        for character in value
    )
    value = re.sub(r"(?i)\b([a-z0-9]+)'s\b", r"\1", value)
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _matches_partial_title(question_tokens: set[str], title: str) -> bool:
    tokens = set(normalize_title(title).split()) - _TITLE_STOP_WORDS
    if not tokens:
        return False
    matched = {token for token in tokens if token in question_tokens}
    # A single distinctive title token supports common short names such as BERT.
    if len(matched) == 1:
        return len(next(iter(matched))) >= 4
    return len(matched) >= 2 and len(matched) / len(tokens) >= 0.34


def resolve_effective_scope(
    question: str,
    documents: Iterable[Document],
    selected_document_ids: list[str] | None,
) -> EffectiveScope:
    available = list(documents)
    selected = set(selected_document_ids) if selected_document_ids is not None else {item.id for item in available}
    in_scope = [item for item in available if item.id in selected]
    question_normalized = normalize_title(question)
    question_tokens = set(question_normalized.split())

    exact = [item for item in available if normalize_title(item.title) and f" {normalize_title(item.title)} " in f" {question_normalized} "]
    exact_tokens = set().union(*(set(normalize_title(item.title).split()) for item in exact)) if exact else set()
    partial_tokens = question_tokens - exact_tokens
    # A full title always identifies its paper, including when it is outside the
    # user's selection. Fuzzy title tokens are resolved only within that selection
    # so generic words such as “IoT” or “security” cannot override user scope.
    partial = [item for item in in_scope if item not in exact and _matches_partial_title(partial_tokens, item.title)]
    exact_in_scope = [item for item in exact if item.id in selected]
    matches = [*exact_in_scope, *partial]
    selected_multi_scope = (
        selected_document_ids is not None
        and len(selected) > 1
        and bool(_MULTI_PAPER_QUERY.search(question))
        and {item.id for item in partial} == selected
        and not exact
    )

    duplicate_exact = len({normalize_title(item.title) for item in exact}) != len(exact)
    if (len(partial) > 1 and not selected_multi_scope) or duplicate_exact:
        titles = "; ".join(sorted({item.title for item in [*exact, *partial]}))
        raise ScopeResolutionError("ambiguous_document_title", f"More than one uploaded paper matches that title reference: {titles}. Select one paper or use its full title.")
    outside_exact = [item for item in exact if item.id not in selected]
    if outside_exact:
        outside_title = outside_exact[0].title
        raise ScopeResolutionError("document_outside_selected_scope", f"The question names “{outside_title}”, but that paper is outside the selected Assistant scope. Select it or enable Search all indexed papers.")
    if selected_multi_scope:
        scope_ids = tuple(item.id for item in available if item.id in selected)
        scope_mode = "selected_papers"
        explicitly_named = False
    elif matches:
        matched_ids = {item.id for item in matches}
        scope_ids = tuple(item.id for item in available if item.id in matched_ids)
        scope_mode = "named_papers"
        explicitly_named = True
    else:
        scope_ids = tuple(item.id for item in available if item.id in selected)
        scope_mode = "selected_papers" if selected_document_ids is not None else "all_indexed_papers"
        explicitly_named = False

    scope_titles = tuple(item.title for item in available if item.id in set(scope_ids))
    return EffectiveScope(scope_mode, scope_ids, scope_titles, explicitly_named)
