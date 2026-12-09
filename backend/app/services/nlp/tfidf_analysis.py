from sklearn.feature_extraction.text import TfidfVectorizer


def _vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        lowercase=False,
        norm="l2",
        max_features=5000,
    )


def document_tfidf(tokens: list[str], max_terms: int = 30) -> dict:
    tokens = [token for token in tokens if any(char.isalnum() for char in token)]
    if not tokens:
        return {"scope": "document_level", "explanation": "Scores rank terms within this document only.", "terms": []}
    try:
        vectorizer = _vectorizer()
        matrix = vectorizer.fit_transform([" ".join(token.casefold() for token in tokens)])
    except ValueError:
        return {"scope": "document_level", "explanation": "Scores rank terms within this document only.", "terms": []}
    names = vectorizer.get_feature_names_out().tolist()
    values = matrix.toarray()[0]
    ranked = sorted(zip(names, values), key=lambda item: (-float(item[1]), item[0]))[:max(0, min(max_terms, 100))]
    return {
        "scope": "document_level",
        "explanation": "Single-document TF-IDF has no cross-document rarity signal; these scores reduce to normalized term frequency within the selected document. They are not probabilities or measures of scientific truth.",
        "terms": [{"term": term, "score": round(float(score), 6)} for term, score in ranked],
    }


def corpus_tfidf(documents: list[dict], max_terms: int = 20) -> dict:
    if len(documents) < 2:
        return {
            "scope": "corpus_relative",
            "explanation": "Select at least two documents to compare terms across a corpus.",
            "documents": [],
        }
    tokenized = [
        " ".join(token.casefold() for token in item["tokens"] if any(char.isalnum() for char in token))
        for item in documents
    ]
    try:
        vectorizer = _vectorizer()
        matrix = vectorizer.fit_transform(tokenized)
        names = vectorizer.get_feature_names_out()
    except ValueError:
        return {
            "scope": "corpus_relative",
            "explanation": "No usable shared vocabulary was found in the selected documents.",
            "documents": [],
        }

    results = []
    for row_number, item in enumerate(documents):
        row = matrix.getrow(row_number)
        ranked = sorted(zip(names[row.indices], row.data), key=lambda entry: (-float(entry[1]), entry[0]))
        results.append({
            "document_id": item["document_id"],
            "title": item["title"],
            "terms": [{"term": term, "score": round(float(score), 6)} for term, score in ranked[:max(0, min(max_terms, 100))]],
        })
    return {
        "scope": "corpus_relative",
        "explanation": "Scores are relative to the selected document set and are not probabilities or measures of scientific truth.",
        "documents": results,
    }
