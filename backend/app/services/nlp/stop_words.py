from nltk.corpus import stopwords
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from app.core.config import settings
import nltk

if str(settings.nltk_data_dir) not in nltk.data.path:
    nltk.data.path.insert(0, str(settings.nltk_data_dir))

PROTECTED_TERMS = {
    "no", "nor", "not", "never", "without", "against", "via", "per", "within", "across",
}


def get_english_stop_words() -> tuple[set[str], str, str | None]:
    try:
        return set(stopwords.words("english")), "nltk_english", None
    except LookupError:
        fallback = set(ENGLISH_STOP_WORDS)
        return fallback, "scikit_learn_fallback", (
            "NLTK English stop-word data is missing; scikit-learn's local English list was used. "
            "Install the NLTK stopwords resource to use the requested list."
        )


def remove_stop_words(tokens: list[str], words: set[str]) -> tuple[list[str], int]:
    filtered = []
    removed = 0
    for token in tokens:
        lower = token.casefold()
        preserve_acronym = token.isupper() and 1 < len(token) <= 6
        if lower in words and lower not in PROTECTED_TERMS and not preserve_acronym:
            removed += 1
        else:
            filtered.append(token)
    return filtered, removed
