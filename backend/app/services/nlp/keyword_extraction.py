from collections import Counter

from app.services.nlp.stop_words import get_english_stop_words, remove_stop_words


def extract_keywords(text_or_tokens: str | list[str], max_keywords: int = 30) -> list[dict]:
    if isinstance(text_or_tokens, str):
        from app.services.nlp.tokenization import tokenize_text

        tokens = tokenize_text(text_or_tokens)["tokens"]
    else:
        tokens = text_or_tokens
    stop_set, _, _ = get_english_stop_words()
    meaningful, _ = remove_stop_words(tokens, stop_set)
    meaningful = [token for token in meaningful if any(char.isalpha() for char in token)]
    frequencies = Counter(token.casefold() for token in meaningful)
    denominator = len(meaningful)
    return [
        {
            "term": term,
            "frequency": count,
            "relative_frequency": round(count / denominator, 6) if denominator else 0.0,
            "rank": rank,
        }
        for rank, (term, count) in enumerate(
            sorted(frequencies.items(), key=lambda item: (-item[1], item[0]))[:max(0, min(max_keywords, 100))],
            start=1,
        )
    ]
