from __future__ import annotations

import re
import unicodedata
from collections import Counter


_HEADING_NAMES = {
    "abstract": "abstract", "introduction": "introduction", "related work": "related_work",
    "background": "background", "method": "methodology", "methods": "methodology",
    "methodology": "methodology", "materials and methods": "methodology",
    "experimental setup": "experimental_setup", "experiments": "experimental_setup",
    "results": "results", "discussion": "discussion", "limitations": "limitations",
    "conclusion": "conclusion", "conclusions": "conclusion", "future work": "future_work",
    "future research": "future_work", "future directions": "future_work", "future work and directions": "future_work",
    "open challenges": "future_work", "references": "references", "bibliography": "references",
    "appendix": "appendix", "appendices": "appendix", "keywords": "author_keywords",
    "index terms": "author_keywords", "acknowledgments": "acknowledgments", "acknowledgements": "acknowledgments",
    "literature review": "related_work", "research methodology": "methodology", "experimental results": "results",
    "evaluation and results": "results", "discussion and conclusion": "discussion", "problem formulation": "problem_formulation",
    "system model": "system_model", "proposed system": "methodology", "implementation": "methodology",
    "case study": "results", "analysis": "results",
}
_HEADING = re.compile(r"^\s*(?:(?:\d+(?:\.\d+)*|[IVX]+)[.)]?\s+)?([A-Za-z][A-Za-z &/-]{1,45})\s*[:.]?\s*$", re.I)
_ABSTRACT_INLINE = re.compile(r"^\s*(?:abstract|a\s*b\s*s\s*t\s*r\s*a\s*c\s*t)\s*(?:[:\-–—.]\s*|\s+)(.+)$", re.I)
_KEYWORDS_INLINE = re.compile(r"^\s*(?:keywords?|index terms)\s*(?:[:\-–—.]\s*|\s+)(.+)$", re.I)
_FIGURE_FRAGMENT = re.compile(r"^\s*(?:fig(?:ure)?\.?|table)\s*\d+[\w.:-]*\s*[:.)-]?.{0,70}$", re.I)
_URL_LINE = re.compile(r"(?:https?://|www\.|\bdoi\s*:\s*10\.)", re.I)
_EMAIL_LINE = re.compile(r"\b[^\s@]+@[^\s@]+\b")
_NUMBERED_CITATION_ONLY = re.compile(r"^\s*(?:\[\s*\d+(?:\s*[-,]\s*\d+)*\s*\]|\(\s*\d{4}\s*\)|\d{1,3}[.)])\s*$")
_LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"})


def normalize_text(text: str | None) -> str:
    """Loss-minimizing Unicode and line normalization for scientific text."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).translate(_LIGATURES)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ").replace("\u00ad", "")
    # Remove only citation-shaped markers from the analysis copy. Original page text is retained.
    text = re.sub(r"\[\s*\d+(?:\s*[,;–—-]\s*\d+)*\s*\]", " ", text)
    text = re.sub(r"\(([A-Z][A-Za-z'’.-]+(?:\s+et\s+al\.)?),\s*(?:19|20)\d{2}[a-z]?\)", " ", text)
    # Join PDF line-wrap hyphenation, but keep lexical hyphens within a line.
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    cleaned = []
    for char in text:
        category = unicodedata.category(char)
        if category == "Cc" and char not in "\n\t":
            continue
        if category == "Cf" and char not in {"\u200c", "\u200d"}:
            continue
        cleaned.append(char)
    lines = [re.sub(r"\s+([,.;:!?])", r"\1", " ".join(line.split())) for line in "".join(cleaned).split("\n")]
    return "\n".join(line for line in lines if line).strip()


def identify_heading(line: str) -> str | None:
    normalized = re.sub(r"\s+", " ", line.strip()).casefold()
    if re.fullmatch(r"a\s*b\s*s\s*t\s*r\s*a\s*c\s*t", normalized):
        return "abstract"
    match = _HEADING.match(normalized)
    if not match:
        return None
    name = re.sub(r"\s+", " ", match.group(1).strip()).casefold()
    mapped = _HEADING_NAMES.get(name)
    if mapped:
        return mapped
    numbered = re.match(r"^\s*(\d+(?:\.\d+)*|[IVX]+)[.)]?\s+(.+?)\s*$", line, re.I)
    if numbered and len(line) <= 90 and len(numbered.group(2).split()) <= 10 and not re.search(r"[,;.!?]$", numbered.group(2)):
        slug = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
        return f"section_{slug}" if slug else None
    return None


def _strip_repeated_lines(pages: list[dict]) -> list[str]:
    normalized_pages = [normalize_text(str(page.get("text") or "")) for page in pages]
    counts = Counter(line.casefold() for page in normalized_pages for line in page.splitlines() if len(line.strip()) >= 8)
    threshold = max(3, (len(pages) + 1) // 2)
    repeated = {line for line, count in counts.items() if count >= threshold}
    cleaned = []
    for page in normalized_pages:
        lines = []
        for line in page.splitlines():
            value = line.strip()
            if not value or value.casefold() in repeated:
                continue
            if re.fullmatch(r"(?:page\s*)?\d{1,4}", value, re.I):
                continue
            if _FIGURE_FRAGMENT.match(value) or _NUMBERED_CITATION_ONLY.match(value):
                continue
            lines.append(value)
        cleaned.append("\n".join(lines))
    return cleaned


def scientific_representation(text: str, pages: list[dict] | None = None) -> dict:
    """Prepare non-destructive NLP text, recognized sections, and source page ranges."""
    source_pages = pages if pages else [{"page_number": 1, "text": text or ""}]
    page_texts = _strip_repeated_lines(source_pages)
    section_rows: list[dict] = []
    current = "front_matter"
    references_started = False
    references_detected = False
    seen_headings: set[str] = set()
    body_pages: list[dict] = []
    body_parts: list[str] = []
    abstract_parts: list[str] = []
    content_headings = {"abstract", "introduction", "background", "related_work", "methodology", "experimental_setup", "results", "discussion", "limitations", "conclusion", "future_work"}
    has_content_heading = any(
        (identify_heading(line) in content_headings or (identify_heading(line) or "").startswith("section_")) or _ABSTRACT_INLINE.match(line)
        for page_text in page_texts for line in page_text.splitlines()
    )
    content_started = False
    for page, page_text in zip(source_pages, page_texts):
        page_number = int(page.get("page_number") or 1)
        page_body: list[str] = []
        lines = page_text.splitlines()
        for line in lines:
            heading = identify_heading(line)
            inline = _ABSTRACT_INLINE.match(line)
            inline_keywords = _KEYWORDS_INLINE.match(line)
            if references_started:
                if heading == "appendix":
                    references_started = False
                    current = heading
                    section_rows.append({"name": heading, "page_start": page_number, "page_end": page_number})
                else:
                    if section_rows and section_rows[-1]["name"] == "references":
                        section_rows[-1]["page_end"] = page_number
                    continue
            if heading:
                if heading in seen_headings and heading != "appendix":
                    current = "unclassified"
                    continue
                seen_headings.add(heading)
                current = heading
                if heading in content_headings:
                    content_started = True
                if heading == "references":
                    references_started = True
                    references_detected = True
                section_rows.append({"name": heading, "page_start": page_number, "page_end": page_number})
                continue
            if inline_keywords:
                if "author_keywords" not in seen_headings:
                    seen_headings.add("author_keywords")
                    current = "author_keywords"
                    section_rows.append({"name": "author_keywords", "page_start": page_number, "page_end": page_number})
                continue
            if inline:
                current = "abstract"
                content_started = True
                section_rows.append({"name": "abstract", "page_start": page_number, "page_end": page_number})
                content = inline.group(1).strip()
                abstract_parts.append(content)
                if content:
                    page_body.append(content)
                continue
            if references_started:
                continue
            if has_content_heading and not content_started:
                continue
            if current == "author_keywords":
                continue
            page_body.append(line)
            if current == "abstract":
                abstract_parts.append(line)
            if section_rows and section_rows[-1]["name"] == current:
                section_rows[-1]["page_end"] = page_number
        body = "\n".join(page_body).strip()
        if body:
            body_pages.append({"page_number": page_number, "text": body})
            body_parts.append(body)
    cleaned = normalize_text("\n\n".join(body_parts))
    # Stable de-duplication when a heading parser encounters repeated TOC terms.
    sections_by_name = {}
    for row in section_rows:
        key = row["name"]
        if key not in sections_by_name:
            sections_by_name[key] = dict(row)
        else:
            sections_by_name[key]["page_start"] = min(sections_by_name[key]["page_start"], row["page_start"])
            sections_by_name[key]["page_end"] = max(sections_by_name[key]["page_end"], row["page_end"])
    sections = list(sections_by_name.values())
    return {
        "text": cleaned,
        "pages": body_pages,
        "sections": sections,
        "abstract_text": normalize_text(" ".join(abstract_parts)),
        "references_excluded": references_detected,
        "normalization": "NFKC, ligature expansion, line-wrap hyphen joining, repeated line and page-number filtering",
    }
