import re

from app.services.nlp.scientific_extraction import scientific_keywords
from app.services.nlp.tokenization import tokenize_text

ABSTRACT_HEADING = re.compile(r"^\s*(?:\d+(?:\.\d+)*\s+)?abstract\s*(?:(?:[:\u2013\u2014-])\s*(.*))?$", re.IGNORECASE)
ABSTRACT_INLINE = re.compile(r"^\s*(?:\d+(?:\.\d+)*\s+)?abstract\s*(?:[:\u2013\u2014-])\s*(.+)$", re.IGNORECASE)
SECTION_HEADING = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\s+)?(?:keywords?|index terms|introduction|background|related work|"
    r"materials and methods|methods|methodology|results|discussion|conclusions?|references|acknowledg(?:e)?ments)\s*[:.]?\s*$",
    re.IGNORECASE,
)
OBJECTIVE_CUE = re.compile(
    r"\b(?:we (?:propose|present|introduce|develop|aim|investigate|evaluate)|"
    r"this (?:study|work|paper) (?:aims? to|proposes?|presents?|introduces?|investigates?|evaluates?))\b",
    re.IGNORECASE,
)


def analyze_abstract(text: str) -> dict:
    lines = text.splitlines()
    start = None
    initial = ""
    for index, line in enumerate(lines):
        match = ABSTRACT_INLINE.match(line.strip()) or ABSTRACT_HEADING.match(line.strip())
        if match:
            start = index + 1
            initial = (match.group(1) or "").strip()
            break
    if start is None:
        return {
            "status": "not_found", "found": False, "text": None, "word_count": 0,
        "key_terms": [], "objective_candidates": [],
            "message": "No clearly labeled abstract section was detected; the full paper was not treated as an abstract.",
        }

    section_lines = [initial] if initial else []
    for line in lines[start:]:
        stripped = line.strip()
        if SECTION_HEADING.match(stripped):
            break
        section_lines.append(stripped)
    abstract = " ".join(line for line in section_lines if line).strip()
    if not abstract:
        return {
            "status": "not_found", "found": False, "text": None, "word_count": 0,
            "key_terms": [], "objective_candidates": [],
            "message": "An abstract heading was present, but no abstract text was detected.",
        }
    abstract = abstract[:10000]
    tokenized = tokenize_text(abstract)
    tokens = tokenized["tokens"]
    sentences = tokenized["sentences"]
    candidates = [sentence.strip() for sentence in sentences if OBJECTIVE_CUE.search(sentence)]
    return {
        "status": "detected", "found": True, "text": abstract,
        "word_count": len(tokens), "key_terms": scientific_keywords(abstract, max_keywords=10),
        "objective_candidates": candidates[:3],
        "message": "Abstract text was detected by its section heading. Objective candidates are quoted spans, not validated claims.",
    }
