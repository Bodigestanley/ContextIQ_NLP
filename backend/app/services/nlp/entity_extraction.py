SUPPORTED_ENTITY_LABELS = {
    "PERSON", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "WORK_OF_ART", "DATE",
}


def extract_entities(doc, context_limit: int = 3, entity_limit: int = 300) -> list[dict]:
    if doc is None:
        return []
    entities: dict[tuple[str, str], dict] = {}
    for entity in doc.ents:
        if entity.label_ not in SUPPORTED_ENTITY_LABELS:
            continue
        text = entity.text.strip()
        if not text:
            continue
        key = (text.casefold(), entity.label_)
        if key not in entities:
            entities[key] = {"text": text[:300], "label": entity.label_, "count": 0, "contexts": []}
        item = entities[key]
        item["count"] += 1
        try:
            context = entity.sent.text.strip()
        except ValueError:
            context = text
        if context and context not in item["contexts"] and len(item["contexts"]) < context_limit:
            item["contexts"].append(context[:500])
    ranked = sorted(entities.values(), key=lambda item: (-item["count"], item["text"].casefold()))
    return ranked[:max(0, min(entity_limit, 300))]
