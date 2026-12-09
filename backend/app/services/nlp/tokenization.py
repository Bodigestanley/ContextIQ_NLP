import re

import nltk
from nltk import sent_tokenize, word_tokenize

from app.core.config import settings

if str(settings.nltk_data_dir) not in nltk.data.path:
    nltk.data.path.insert(0, str(settings.nltk_data_dir))

FALLBACK_WORD = re.compile(r"[^\W_]+(?:[’'./+\-][^\W_]+)*(?:\+\+|#)?", re.UNICODE)
FALLBACK_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[\w\"'(])", re.UNICODE)


def tokenize_words(text: str) -> tuple[list[str], str]:
    if not text.strip():
        return [], "nltk_treebank"
    try:
        raw_tokens = word_tokenize(text, language="english", preserve_line=True)
        tokens = [token.strip(".,;:!?()[]{}<>\"“”‘’`") for token in raw_tokens]
        return [token for token in tokens if any(char.isalnum() for char in token)], "nltk_treebank"
    except LookupError:
        return [token.strip(".,;:!?()[]{}<>\"“”‘’`") for token in FALLBACK_WORD.findall(text)], "regex_fallback"


def tokenize_text(text: str) -> dict:
    if not text.strip():
        return {"sentences": [], "tokens": [], "sentence_source": "nltk", "word_source": "nltk_treebank"}
    try:
        sentences = [sentence.strip() for sentence in sent_tokenize(text, language="english") if sentence.strip()]
        sentence_source = "nltk"
    except LookupError:
        sentences = [part.strip() for part in FALLBACK_SENTENCE.split(text) if part.strip()]
        sentence_source = "regex_fallback"

    tokens, word_source = tokenize_words(text)

    return {
        "sentences": sentences,
        "tokens": tokens,
        "sentence_source": sentence_source,
        "word_source": word_source,
    }
