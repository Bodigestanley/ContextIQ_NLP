from __future__ import annotations

import re
import unicodedata
from collections import Counter

from app.services.nlp.stop_words import get_english_stop_words, remove_stop_words

_NOISE = {
    "al", "et", "fig", "figure", "figures", "table", "tables", "doi", "http", "https", "www",
    "pp", "vol", "volume", "issue", "journal", "copyright", "license", "received", "accepted",
    "author", "authors", "corresponding", "affiliation", "affiliations", "email", "university",
    "department", "institute", "introduction", "references", "abstract", "keywords", "index terms",
    "paper", "papers", "article", "study", "studies", "research", "work", "approach", "proposed",
    "result", "results", "method", "methods", "based", "using", "used", "use", "show", "shown",
    "data", "system", "systems", "application", "applications", "model", "models", "one", "two",
    "also", "however", "therefore", "thus", "may", "can", "could", "would", "should", "among", "yes",
}
_URL = re.compile(r"(?:https?://|www\.|doi\s*:)", re.I)
_CITATION_FRAGMENT = re.compile(r"^(?:al\.?|et al\.?|fig(?:ure)?\.?|table|pp?\.?|vol\.?|no\.?|[\W_]+)$", re.I)
_ACRONYM = re.compile(r"^(?:[A-Z][A-Z0-9/+.-]{1,17}|[A-Za-z][A-Za-z0-9]*[A-Z][A-Za-z0-9-]*)$")
_TECH_CUES = re.compile(r"\b(?:algorithm|model|architecture|protocol|framework|dataset|metric|method|mechanism|classifier|scheduler|orchestrat\w*|learning|network|transformer|benchmark|encryption|authentication|consensus|detection|optimization|inference|training|security|computing|simulation|evaluation|technology|cybersecurity|artificial intelligence|internet of things|blockchain|cryptocurrenc\w*|distributed ledger|transaction|validator|peer-to-peer|chain|wallet|coin|payment|smart contract|device|sensor|kubernetes|pod|cluster)\b", re.I)
_CONTEXT_TERMS = re.compile(r"\b(?:artificial intelligence|machine learning|model|algorithm|network|protocol|blockchain|cryptocurrenc\w*|token|consensus|distributed ledger|computer vision|language model|dataset|classifier|framework|architecture|kubernetes|cloud|cybersecurity|internet of things|\bAI/ML\b|\bAI\b|\bML\b)\b", re.I)
_GENERIC_CONCEPTS = {"model", "training", "inference", "network", "security", "algorithm", "method", "system", "data", "technology", "framework", "approach", "evaluation", "detection", "computing", "application", "performance", "the model", "the network", "our model", "the method", "the algorithm", "the framework"}
_SUPPORTED_ENTITY_LABELS = {"PERSON", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "WORK_OF_ART", "DATE"}
_CONTEXT_AMBIGUOUS_TECH_TERMS = {"ai", "blockchain", "bitcoin", "node", "kubernetes", "transformer"}


def _page_for(context: str, pages: list[dict]) -> int | None:
    folded = context.casefold()
    for page in pages:
        if folded and folded in str(page.get("text", "")).casefold():
            return int(page.get("page_number") or 1)
    # PDF line wrapping can differ between source and analysis representations.
    needle = re.sub(r"\W+", " ", folded).strip()[:90]
    if needle:
        for page in pages:
            source = re.sub(r"\W+", " ", str(page.get("text", "")).casefold())
            if needle in source:
                return int(page.get("page_number") or 1)
    return None


def _in_references(context: str) -> bool:
    return bool(re.search(r"\b(?:references|bibliography|proceedings|vol\.|doi:|et al\.)\b", context, re.I))


def extract_scientific_entities(doc, pages: list[dict] | None = None, *, limit: int = 300) -> tuple[list[dict], list[dict]]:
    if doc is None:
        return [], []
    pages = pages or []
    kept: dict[tuple[str, str], dict] = {}
    rejected: Counter[tuple[str, str, str]] = Counter()
    labels_by_term: dict[str, Counter[str]] = {}
    term_occurrences: Counter[str] = Counter()
    term_technical_contexts: Counter[str] = Counter()
    technical_noun_phrases: set[str] = set()
    try:
        for chunk in getattr(doc, "noun_chunks", []):
            phrase = re.sub(r"^(?:the|a|an|our|this|these|those)\s+", "", chunk.text.strip(), flags=re.I)
            if phrase and _TECH_CUES.search(phrase):
                technical_noun_phrases.add(re.sub(r"\s+", " ", phrase).casefold())
    except (ValueError, AttributeError):
        pass
    raw_rows = []
    for ent in doc.ents:
        label = str(ent.label_ or "UNKNOWN").upper()
        text = unicodedata.normalize("NFKC", ent.text).strip(" \t\r\n.,;:!?()[]{}<>\"'`*")
        if label not in _SUPPORTED_ENTITY_LABELS:
            rejected[(text or ent.text, label, "unsupported_model_label")] += 1
            continue
        if not text or (not any(ch.isalpha() for ch in text) and label != "DATE"):
            rejected[(text or ent.text, label, "empty_or_punctuation")] += 1
            continue
        context = ent.sent.text.strip() if ent.sent is not None else text
        folded = re.sub(r"\s+", " ", text).casefold()
        outside_context = re.sub(re.escape(text), " ", context, flags=re.I)
        term_occurrences[folded] += 1
        if _TECH_CUES.search(outside_context):
            term_technical_contexts[folded] += 1
        if _CITATION_FRAGMENT.match(folded) or re.fullmatch(r"(?:et\s+al\.?|al\.?|fig(?:ure)?\.?)(?:\s*\d+)?", folded, re.I):
            rejected[(text, label, "citation_or_figure_fragment")] += 1
            continue
        if re.match(r"^(?:fig(?:ure)?|table)\.?\s*\d*", folded) or _in_references(context):
            rejected[(text, label, "figure_or_bibliography_context")] += 1
            continue
        if _URL.search(text) or (re.fullmatch(r"\d{1,4}(?:[a-z])?", folded) and label != "DATE"):
            rejected[(text, label, "url_or_bare_number")] += 1
            continue
        # Abbreviations with a nearby technical expansion are concepts, not proper-name entities.
        if len(text) <= 12 and _ACRONYM.match(text) and _TECH_CUES.search(outside_context):
            rejected[(text, label, "technical_abbreviation_context")] += 1
            continue
        if folded in technical_noun_phrases and label in {"PERSON", "GPE", "LOC", "ORG", "PRODUCT", "WORK_OF_ART"}:
            rejected[(text, label, "technical_noun_phrase_not_named_entity")] += 1
            continue
        # Context-sensitive spaCy false positives observed in scientific prose.
        if label in {"PERSON", "GPE", "LOC"} and _TECH_CUES.search(outside_context):
            if re.search(r"\b(?:blockchain|bitcoin|ethereum|transformer|kubernetes|docker|openstack|\bAI\b|\bML\b)\b", text, re.I):
                rejected[(text, label, "technical_term_in_scientific_context")] += 1
                continue
        # spaCy frequently labels the lowercase common noun "node" as a place or
        # organization in networking/blockchain prose. Preserve the prediction in
        # diagnostics, but do not present that common noun as a named entity.
        if folded == "node" and (
            text == text.casefold()
            or _TECH_CUES.search(outside_context)
            or re.search(r"\b(?:network|block|cluster|peer|validator|distributed|compute|ledger|hash|miner)\b", outside_context, re.I)
        ):
            rejected[(text, label, "technical_noun_not_named_entity")] += 1
            continue
        page = _page_for(context, pages)
        raw_rows.append((folded, label, text, context, page))
        labels_by_term.setdefault(folded, Counter())[label] += 1

    # A surface with incompatible spaCy labels is retained only under its dominant label;
    # original label counts remain available in diagnostics for auditability.
    dominant = {term: counts.most_common(1)[0][0] for term, counts in labels_by_term.items()}
    for folded, label, text, context, page in raw_rows:
        if (folded in _CONTEXT_AMBIGUOUS_TECH_TERMS and label in {"PERSON", "GPE", "LOC"} and term_occurrences[folded] >= 3
                and term_technical_contexts[folded] / term_occurrences[folded] >= 0.5):
            rejected[(text, label, "technical_term_dominant_context")]+=1
            continue
        if label != dominant[folded]:
            rejected[(text, label, "inconsistent_entity_type")] += 1
            continue
        key = (folded, label)
        item = kept.setdefault(key, {
            "text": text[:300], "label": label, "model_label": label, "count": 0,
            "contexts": [], "source_pages": [],
        })
        item["count"] += 1
        if context and context not in item["contexts"] and len(item["contexts"]) < 3:
            item["contexts"].append(context[:500])
        if page is not None and page not in item["source_pages"]:
            item["source_pages"].append(page)
    ranked = sorted(kept.values(), key=lambda item: (-item["count"], item["text"].casefold()))[:max(0, min(limit, 300))]
    rejected_rows = [
        {"text": text[:120], "model_label": label, "reason": reason, "count": count}
        for (text, label, reason), count in rejected.most_common(100)
    ]
    return ranked, rejected_rows


def extract_technical_concepts(doc, pages: list[dict] | None = None, *, limit: int = 100) -> list[dict]:
    if doc is None:
        return []
    pages = pages or []
    candidates: Counter[str] = Counter()
    contexts: dict[str, list[str]] = {}
    surfaces: dict[str, str] = {}
    try:
        spans = doc.noun_chunks
        for chunk in spans:
            phrase = re.sub(r"\s+", " ", chunk.text.strip(" \t\r\n.,;:!?()[]{}<>\"'`"))
            phrase = re.sub(r"^(?:the|a|an|our|this|these|those)\s+", "", phrase, flags=re.I)
            if len(phrase) < 3 or len(phrase) > 90 or not _TECH_CUES.search(phrase):
                continue
            if phrase.casefold() in _GENERIC_CONCEPTS:
                continue
            if len(phrase.split()) == 1 and not (_ACRONYM.match(phrase) or phrase[:1].isupper()):
                continue
            if _in_references(chunk.sent.text) or _URL.search(phrase):
                continue
            key = phrase.casefold()
            candidates[key] += 1
            surfaces.setdefault(key, phrase)
            contexts.setdefault(key, [])
            context = chunk.sent.text.strip()
            if context and context not in contexts[key] and len(contexts[key]) < 2:
                contexts[key].append(context[:500])
    except (ValueError, AttributeError):
        pass
    # Acronyms are included only when the sentence supplies a technical context.
    for ent in doc.ents:
        phrase = ent.text.strip()
        context = ent.sent.text.strip() if ent.sent is not None else phrase
        outside_context = re.sub(re.escape(phrase), " ", context, flags=re.I)
        if not _ACRONYM.match(phrase) or not _TECH_CUES.search(outside_context) or _in_references(context):
            continue
        key = phrase.casefold()
        candidates[key] += 1
        surfaces.setdefault(key, phrase)
        contexts.setdefault(key, [])
        if context not in contexts[key] and len(contexts[key]) < 2:
            contexts[key].append(context[:500])
    results = []
    for key, count in candidates.most_common(limit):
        phrase = key
        snippets = contexts.get(key, [])
        results.append({
            "text": surfaces.get(phrase, phrase),
            "type": "technical_concept",
            "subtype": "general_technical_concept",
            "count": int(count),
            "contexts": snippets,
            "source_pages": sorted({page for snippet in snippets if (page := _page_for(snippet, pages)) is not None}),
        })
    return results


def _normalize_variant(term: str) -> str:
    value = term.casefold().strip()
    if " " in value or "-" in value or "/" in value or (value.isupper() and len(value) <= 6):
        return value
    if len(value) > 5 and value.endswith("ies"):
        return value[:-3] + "y"
    return value


def scientific_keywords(text: str, *, max_keywords: int = 30) -> list[dict]:
    from app.services.nlp.tokenization import tokenize_text

    stop, _, _ = get_english_stop_words()
    text = _URL.sub(" ", text)
    tokens = tokenize_text(text)["tokens"]
    kept, _ = remove_stop_words(tokens, stop)
    filtered = []
    protected_acronyms = {
        unicodedata.normalize("NFKC", token).casefold()
        for token in kept if len(token) <= 12 and sum(char.isupper() for char in token) >= 2
        and sum(char.isupper() for char in token) / max(1, sum(char.isalpha() for char in token)) >= 0.5
    }
    for token in kept:
        normalized = unicodedata.normalize("NFKC", token).casefold().strip(".,;:!?()[]{}\"'`")
        if not normalized or not any(ch.isalpha() for ch in normalized) or normalized in _NOISE or _URL.search(normalized):
            continue
        if len(normalized) < 2 or re.fullmatch(r"(?:[a-z]\.)+", normalized):
            continue
        if re.fullmatch(r"(?:[a-z]{1,3}\.){1,4}", normalized):
            continue
        filtered.append(normalized)
    raw_counts = Counter(filtered)
    raw_forms = set(raw_counts)
    def normalize_token(token: str) -> str:
        if token in protected_acronyms:
            return token
        if " " in token or "-" in token or "/" in token or (token.isupper() and len(token) <= 6):
            return token
        if len(token) > 5 and token.endswith("ies"):
            return token[:-3] + "y"
        if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")) and token[:-1] in raw_forms:
            return token[:-1]
        return token

    unigram_counts: Counter[str] = Counter()
    surfaces: dict[str, str] = {}
    for token in filtered:
        key = normalize_token(token)
        unigram_counts[key] += 1
        surfaces.setdefault(key, key)
    phrase_counts: Counter[str] = Counter()
    for left, right in zip(filtered, filtered[1:]):
        if left in _NOISE or right in _NOISE or len(left) < 2 or len(right) < 2:
            continue
        phrase = f"{normalize_token(left)} {normalize_token(right)}"
        if len(phrase) <= 48:
            phrase_counts[phrase] += 1
            surfaces.setdefault(phrase, phrase)
    # Repeated phrases are useful; one-off adjacent pairs add more noise than signal.
    ranked = [(term, count, "phrase") for term, count in phrase_counts.items() if count >= 2]
    ranked.extend((term, count, "term") for term, count in unigram_counts.items())
    ranked.sort(key=lambda row: (-row[1], 0 if row[2] == "phrase" else 1, row[0]))
    denominator = max(1, len(filtered))
    return [
        {"term": surfaces[term], "frequency": count, "relative_frequency": round(count / denominator, 6), "rank": rank, "term_type": kind}
        for rank, (term, count, kind) in enumerate(ranked[:max(0, min(max_keywords, 100))], start=1)
    ]
