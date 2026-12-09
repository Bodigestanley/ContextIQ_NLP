from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.core.config import settings

TOKEN_RE = re.compile(r"\w+(?:['’][\w]+)*|[^\w\s]", re.UNICODE)
SENTENCE_RE = re.compile(r"[^.!?]+(?:[.!?]+|$)", re.DOTALL)


@dataclass(frozen=True)
class TextSegment:
    text: str
    token_count: int
    page_number: int | None


def _split_long_sentence(text: str, page_number: int | None, target: int, overlap: int) -> list[TextSegment]:
    matches = list(TOKEN_RE.finditer(text))
    if len(matches) <= target:
        return [TextSegment(text.strip(), len(matches), page_number)]
    stride = max(1, target - overlap)
    segments: list[TextSegment] = []
    for start in range(0, len(matches), stride):
        end = min(start + target, len(matches))
        snippet = text[matches[start].start():matches[end - 1].end()].strip()
        if snippet:
            segments.append(TextSegment(snippet, end - start, page_number))
        if end == len(matches):
            break
    return segments


def _page_segments(page: dict[str, Any], target: int, overlap: int) -> list[TextSegment]:
    text = page.get("text")
    page_number = page.get("page_number")
    if not isinstance(text, str) or not text.strip():
        return []
    if not isinstance(page_number, int) or page_number < 1:
        page_number = None

    segments: list[TextSegment] = []
    for paragraph in re.split(r"\n\s*\n", text):
        for match in SENTENCE_RE.finditer(paragraph):
            sentence = match.group(0).strip()
            if sentence and TOKEN_RE.search(sentence):
                segments.extend(_split_long_sentence(sentence, page_number, target, overlap))
    return segments


def chunk_pages(
    pages: list[dict[str, Any]],
    target_tokens: int | None = None,
    overlap_tokens: int | None = None,
    max_chunks: int | None = None,
) -> list[dict[str, Any]]:
    """Split page text on paragraphs/sentences with word-safe token-window fallback.

    Counts use a deterministic Unicode word/punctuation approximation rather than
    the model tokenizer. It is intentionally bounded to keep extraction independent
    of model installation; the embedding service windows longer chunks to fit the
    model's tokenizer limit so all chunk text contributes to the stored vector.
    """
    target = target_tokens if target_tokens is not None else settings.semantic_chunk_target_tokens
    overlap = overlap_tokens if overlap_tokens is not None else settings.semantic_chunk_overlap_tokens
    limit = max_chunks if max_chunks is not None else settings.semantic_max_document_chunks
    if target < 1 or overlap < 0 or overlap >= target:
        raise ValueError("Chunk target must be positive and overlap must be smaller than the target")
    if limit < 1:
        raise ValueError("Maximum chunk count must be positive")

    segments = [segment for page in pages for segment in _page_segments(page, target, overlap)]
    chunks: list[dict[str, Any]] = []
    start = 0
    while start < len(segments):
        end = start
        count = 0
        while end < len(segments) and count + segments[end].token_count <= target:
            count += segments[end].token_count
            end += 1
        if end == start:
            count = segments[end].token_count
            end += 1

        selected = segments[start:end]
        chunk_text = "\n".join(segment.text for segment in selected).strip()
        if chunk_text:
            page_numbers = [segment.page_number for segment in selected if segment.page_number is not None]
            chunks.append({
                "chunk_index": len(chunks),
                "page_start": min(page_numbers) if page_numbers else None,
                "page_end": max(page_numbers) if page_numbers else None,
                "chunk_text": chunk_text,
                "token_count": len(TOKEN_RE.findall(chunk_text)),
            })
            if len(chunks) > limit:
                raise ValueError(f"Document produces more than the configured {limit:,} chunks")
        if end >= len(segments):
            break

        next_start = end
        overlap_count = 0
        while next_start > start and overlap_count + segments[next_start - 1].token_count <= overlap:
            next_start -= 1
            overlap_count += segments[next_start].token_count
        start = next_start if next_start > start else end
    return chunks
