from functools import lru_cache

from app.core.config import settings

SPACY_MODEL = "en_core_web_sm"


@lru_cache(maxsize=1)
def load_spacy_model():
    try:
        import spacy

        nlp = spacy.load(SPACY_MODEL)
        nlp.max_length = max(nlp.max_length, settings.nlp_max_text_chars + 1)
        return nlp, None
    except (ImportError, OSError):
        return None, (
            "spaCy English model is unavailable. Install it with "
            "'.\\.venv\\Scripts\\python.exe -m spacy download en_core_web_sm'."
        )


def process_with_spacy(text: str):
    if not text:
        return None, None
    nlp, error = load_spacy_model()
    if nlp is None:
        return None, error
    try:
        return next(nlp.pipe([text], batch_size=1)), None
    except (ValueError, RuntimeError):
        return None, "spaCy could not process this text within the configured document limit."
