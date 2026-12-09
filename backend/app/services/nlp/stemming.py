from nltk.stem import PorterStemmer


_STEMMER = PorterStemmer()


def stem_samples(tokens: list[str], limit: int = 40) -> list[dict[str, str]]:
    results = []
    seen = set()
    for token in tokens:
        key = token.casefold()
        if key in seen:
            continue
        seen.add(key)
        results.append({"original": token, "stem": _STEMMER.stem(token.lower())})
        if len(results) >= limit:
            break
    return results
