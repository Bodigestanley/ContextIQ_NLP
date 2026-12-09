def lemmatize_doc(doc, limit: int = 60) -> list[dict[str, str]]:
    if doc is None:
        return []
    results = []
    seen = set()
    for token in doc:
        if token.is_space or token.is_punct or not any(char.isalnum() for char in token.text):
            continue
        key = (token.text.casefold(), token.pos_)
        if key in seen:
            continue
        seen.add(key)
        results.append({"token": token.text, "lemma": token.lemma_ or token.text.lower(), "part_of_speech": token.pos_ or "UNKNOWN"})
        if len(results) >= limit:
            break
    return results
