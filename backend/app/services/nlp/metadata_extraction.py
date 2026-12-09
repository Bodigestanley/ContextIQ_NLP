from __future__ import annotations

import re
from pathlib import Path

from app.services.nlp.preprocessing import normalize_text

_DOI = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.I)
_EMAIL_LINE = re.compile(r"\b[^\s@]+@[^\s@]+\b")
_YEAR = re.compile(r"\b(?:©|copyright\s*)\s*(20\d{2})\b|\((20\d{2})\)\s*(?:\d{1,3}:\d+|\d{1,3},\s*\d{1,3})|date of (?:current version|publication)[^\n]{0,100}?\b(20\d{2})\b", re.I)
_AFFILIATION = re.compile(r"\b(university|institute|department|laborator|school of|google (?:brain|research|ai)|\bemail\b|\bcorrespondence\b)\b", re.I)
_KEYWORD_HEADING = re.compile(r"^\s*(?:keywords?|index terms)\s*[:—-]?\s*(.*)$", re.I)


def _value(metadata: dict, *keys: str) -> str:
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def extract_metadata(*, title: str, filename: str, metadata: dict | None, pages: list[dict], category: str | None = None) -> dict:
    raw = metadata if isinstance(metadata, dict) else {}
    first_page = normalize_text(str((pages or [{}])[0].get("text") or ""))
    lines = [line.strip() for line in first_page.splitlines() if line.strip()]
    fallback = Path(filename or title or "document.pdf").stem
    embedded_title = _value(raw, "title", "Title")
    chosen_title = embedded_title if embedded_title and embedded_title.casefold() not in {fallback.casefold(), filename.casefold()} else ""
    title_source = "pdf_metadata" if chosen_title else "unavailable"
    if not chosen_title:
        # First-page title candidates should look like a title and appear before author/affiliation details.
        candidates = []
        # Some PDF parsers emit the abstract/body before the title on page 1.
        # Keep a bounded first-page scan so a later title block can still be found.
        for line_index, line in enumerate(lines[:120]):
            if len(line) < 15 or len(line) > 260 or _DOI.search(line) or _AFFILIATION.search(line):
                continue
            if re.match(r"^(?:abstract|keywords?|index terms|introduction|references)\b", line, re.I):
                continue
            if "©" in line or re.search(r"\bthe authors?\b", line, re.I):
                continue
            if re.search(r"\b(?:received|accepted|published|open access|copyright|license|permission|grants?|reproduce|scholarly|journal|review|proceedings|vol\.)\b", line, re.I) or re.search(r"\(20\d{2}\)\s+\d{1,3}:\d+", line):
                continue
            if _DOI.search(line) or re.search(r"\b(?:has|have|was|were|are|shows?|demonstrates?|suggests?|indicates?|proposes?|consists|contains|includes|exposes|provides|poses|presents|focuses|aims?)\b", line, re.I):
                continue
            if re.search(r"[.!?]\s*$", line):
                continue
            if "@" in line or re.fullmatch(r"[\W\d_]+", line):
                continue
            candidates.append((line_index, line))
        # The largest readable early line is more likely a wrapped title than a short running header.
        if candidates:
            keyword_positions = [i for i, line in enumerate(lines[:120]) if re.match(r"^(?:keywords?|index terms)\b", line, re.I)]
            later_title_candidates = [item for item in candidates if keyword_positions and item[0] > keyword_positions[-1]]
            title_index, chosen_title = later_title_candidates[0] if later_title_candidates else candidates[0]
            if title_index + 1 < len(lines):
                continuation = lines[title_index + 1]
                if (len(chosen_title) < 120 and continuation[:1].islower()
                        and continuation in {candidate[1] for candidate in candidates}
                        and not _AFFILIATION.search(continuation)):
                    chosen_title = f"{chosen_title} {continuation}"
                if (len(continuation) <= 100 and not _AFFILIATION.search(continuation)
                        and not _EMAIL_LINE.search(continuation) and not _DOI.search(continuation)
                        and not re.search(r"\b(?:abstract|keywords?|received|accepted|published)\b", continuation, re.I)
                        and not re.search(r"[.!?]\s*$", continuation)):
                    title_tail = chosen_title.casefold().rstrip()
                    needs_continuation = title_tail.endswith((" for", " of", " to", " and", " with", " in", " the", " a", " an", " by", " from", " based on"))
                    if len(chosen_title) < 100 and needs_continuation:
                        chosen_title = f"{chosen_title} {continuation}"
            title_source = "first_page_text_inferred"
    if not chosen_title:
        chosen_title = fallback
        title_source = "filename_fallback"

    metadata_authors = _value(raw, "author", "Author", "authors")
    author_source = "pdf_metadata" if metadata_authors else "unavailable"
    text_authors: list[str] = []
    if lines:
        title_position = next((i for i, line in enumerate(lines) if line.casefold() == chosen_title.casefold() or chosen_title.casefold().startswith(line.casefold())), -1)
        if title_position >= 0:
            author_start = title_position + 1
            if author_start < len(lines):
                continuation = lines[author_start]
                suffix = chosen_title[len(lines[title_position]):].strip()
                if suffix and continuation.casefold() in suffix.casefold():
                    author_start += 1
            for line in lines[author_start:author_start + 18]:
                if _DOI.search(line) or re.match(r"^(?:abstract|keywords?)\b", line, re.I):
                    break
                if _AFFILIATION.search(line) or "@" in line:
                    continue
                line = re.sub(r"\([^)]*(?:member|ieee|senior)[^)]*\)", " ", line, flags=re.I)
                for candidate in re.split(r",|\bAND\b|·", line, flags=re.I):
                    candidate = re.sub(r"[\s*†‡§∗¹²³⁴⁵⁶⁷⁸⁹⁰\d,]+$", "", candidate).strip(" ,.;")
                    candidate = re.sub(r"\s+[a-z]{1,2}$", "", candidate, flags=re.I).strip(" ,.;*")
                    words = candidate.replace(".", "").split()
                    if 2 <= len(words) <= 5 and all(word[:1].isupper() for word in words):
                        if candidate.casefold() not in {value.casefold() for value in text_authors}:
                            text_authors.append(candidate)
    metadata_author_list = [part.strip() for part in re.split(r"\s*[;,]\s*", metadata_authors) if part.strip()]
    authors_list = list(dict.fromkeys([*metadata_author_list, *text_authors]))[:20]
    authors = "; ".join(authors_list) or None
    if text_authors and metadata_authors:
        author_source = "pdf_metadata_and_first_page_text_inferred"
    elif text_authors:
        author_source = "first_page_text_inferred"

    doi_match = _DOI.search(first_page) or _DOI.search(" ".join(str(v) for v in raw.values() if isinstance(v, str)))
    doi = doi_match.group(0).rstrip(".,;)") if doi_match else None
    year_match = _YEAR.search("\n".join(lines[:40]))
    year_source = "first_page_publication_statement"
    if year_match is None:
        subject = _value(raw, "subject", "Subject")
        year_match = re.search(r"(?:;\s*|\(\s*)(20\d{2})(?:\s*[;),])", subject)
        year_source = "pdf_metadata_citation" if year_match else "unavailable"
        year_value = year_match.group(1) if year_match else None
    else:
        year_value = next(group for group in year_match.groups() if group)
    publication_year = int(year_value) if year_value else None
    venue = _value(raw, "journal", "venue", "conference")
    if not venue:
        subject = _value(raw, "subject", "Subject")
        venue = subject.split(";", 1)[0].split(",", 1)[0].strip() if subject else ""
    venue_source = "pdf_metadata" if venue else "unavailable"

    author_keywords = []
    capture = False
    for line in lines[:80]:
        match = _KEYWORD_HEADING.match(line)
        if match:
            capture = True
            value = match.group(1).strip()
            if value:
                author_keywords.extend(part.strip(" ;,.\t") for part in re.split(r"[;,|·•]", value) if part.strip(" ;,.\t"))
            continue
        if capture:
            if re.fullmatch(r"a\s*b\s*s\s*t\s*r\s*a\s*c\s*t", line, re.I) or re.match(r"^(?:(?:(?:\d+(?:\.\d+)*)|[IVX]+)[.)]?\s+)?(?:abstract|introduction|background|related work|methodology|references)\b", line, re.I):
                break
            if len(line) > 160 or _AFFILIATION.search(line) or _EMAIL_LINE.search(line) or re.fullmatch(r"\d+", line) or re.search(r"\b(?:received|accepted|published|copyright|doi|corresponding author)\b|©", line, re.I):
                break
            author_keywords.extend(part.strip(" ;,.\t") for part in re.split(r"[;,|·•]", line) if part.strip(" ;,.\t"))
            if sum(map(len, author_keywords)) > 500:
                break
    author_keywords = [value for value in dict.fromkeys(author_keywords) if len(value) <= 70 and len(value.split()) <= 10
                       and not re.match(r"^(?:[A-Z]\s+)?[A-Z][a-z]+\s+[A-Z][a-z]+$", value)
                       and not re.match(r"^(?:the|this|we|received|accepted|published)\b", value, re.I)][:30]
    if not author_keywords:
        embedded_keywords = _value(raw, "keywords", "Keywords")
        if embedded_keywords:
            author_keywords = list(dict.fromkeys(part.strip() for part in re.split(r"[;,|]", embedded_keywords) if part.strip()))[:30]
            if author_keywords:
                author_keywords_source = "pdf_metadata"
            else:
                author_keywords_source = "unavailable"
        else:
            author_keywords_source = "unavailable"
    else:
        author_keywords_source = "first_page_text"
    return {
        "title": chosen_title,
        "title_source": title_source,
        "authors": authors or None,
        "authors_source": author_source,
        "publication_year": publication_year,
        "publication_year_source": year_source if publication_year else "unavailable",
        "doi": doi,
        "doi_source": "first_page_or_pdf_metadata" if doi else "unavailable",
        "journal_or_conference": venue or None,
        "venue_source": venue_source,
        "author_keywords": author_keywords,
        "author_keywords_source": author_keywords_source,
        "category": category,
        "category_source": "existing_document_category" if category else "unavailable",
    }
