from collections import Counter
from statistics import mean

from app.core.config import settings
from app.services.nlp.abstract_analysis import analyze_abstract
from app.services.nlp.metadata_extraction import extract_metadata
from app.services.nlp.lemmatization import lemmatize_doc
from app.services.nlp.preprocessing import scientific_representation
from app.services.nlp.scientific_extraction import extract_scientific_entities, extract_technical_concepts, scientific_keywords
from app.services.nlp.spacy_support import SPACY_MODEL, process_with_spacy
from app.services.nlp.stemming import stem_samples
from app.services.nlp.stop_words import get_english_stop_words, remove_stop_words
from app.services.nlp.tfidf_analysis import document_tfidf
from app.services.nlp.tokenization import tokenize_text, tokenize_words

PROCESSING_VERSION = "nlp-v2"
TOKEN_SAMPLE_LIMIT = 50
TEXT_PREVIEW_LIMIT = 1600


def analyze_text(text: str, max_keywords: int = 30, *, pages: list[dict] | None = None,
                 document_metadata: dict | None = None, document_title: str = "",
                 original_filename: str = "", category: str | None = None) -> dict:
    if len(text) > settings.nlp_max_text_chars:
        raise ValueError(f"Document text exceeds the {settings.nlp_max_text_chars:,} character NLP limit.")
    representation = scientific_representation(text, pages)
    cleaned = representation["text"]
    tokenized = tokenize_text(cleaned)
    tokens = tokenized["tokens"]
    sentences = tokenized["sentences"]
    stop_set, stop_source, stop_warning = get_english_stop_words()
    filtered, removed_count = remove_stop_words(tokens, stop_set)
    spacy_doc, spacy_warning = process_with_spacy(cleaned)
    entities, entity_review = extract_scientific_entities(spacy_doc, representation["pages"])
    technical_concepts = extract_technical_concepts(spacy_doc, representation["pages"])
    abstract_source = f"Abstract\n{representation['abstract_text']}\n\nIntroduction"
    abstract_analysis = analyze_abstract(abstract_source) if representation["abstract_text"] else analyze_abstract(cleaned)
    metadata = extract_metadata(
        title=document_title, filename=original_filename, metadata=document_metadata or {},
        pages=pages or [{"page_number": 1, "text": text}], category=category,
    )

    sentence_lengths = [len(tokenize_words(sentence)[0]) for sentence in sentences]
    meaningful_characters = [sum(char.isalnum() for char in token) for token in tokens]
    statistics = {
        "sentence_count": len(sentences),
        "word_count": len(tokens),
        "unique_word_count": len({token.casefold() for token in tokens}),
        "average_sentence_length": round(mean(sentence_lengths), 2) if sentence_lengths else 0.0,
        "average_word_length": round(mean(meaningful_characters), 2) if meaningful_characters else 0.0,
        "character_count": len(cleaned),
        "meaningful_token_count": len(filtered),
        "stop_word_count": removed_count,
    }

    capabilities = {
        "sentence_tokenization": tokenized["sentence_source"],
        "word_tokenization": tokenized["word_source"],
        "stop_words": stop_source,
        "spacy_model": SPACY_MODEL if spacy_doc is not None else "unavailable",
        "lemmatization": spacy_doc is not None,
        "named_entity_recognition": spacy_doc is not None,
    }
    warnings = []
    if tokenized["sentence_source"] != "nltk":
        warnings.append("NLTK punkt_tab data is missing; sentence tokenization used a local regex fallback.")
    if stop_warning:
        warnings.append(stop_warning)
    if spacy_warning:
        warnings.append(spacy_warning)
    if not representation["sections"]:
        warnings.append("No supported section headings were detected; the normalized full text was analyzed.")
    else:
        warnings.append("Section boundaries and first-page metadata extraction are heuristic; check the source PDF.")
    if entity_review:
        warnings.append("Some spaCy predictions were excluded or merged by citation and scientific-context filters; inspect entity diagnostics if needed.")

    return {
        "processing_version": PROCESSING_VERSION,
        "processed_text_preview": cleaned[:TEXT_PREVIEW_LIMIT],
        "sections": representation["sections"],
        "metadata": metadata,
        "technical_concepts": technical_concepts,
        "entity_review": entity_review,
        "statistics": statistics,
        "tokenization": {
            "sentence_count": len(sentences),
            "word_count": len(tokens),
            "sentences_sample": [sentence[:500] for sentence in sentences[:10]],
            "original_tokens_sample": tokens[:TOKEN_SAMPLE_LIMIT],
        },
        "stop_words": {
            "source": stop_source,
            "stop_word_count": removed_count,
            "meaningful_token_count": len(filtered),
            "original_tokens_sample": tokens[:TOKEN_SAMPLE_LIMIT],
            "filtered_tokens_sample": filtered[:TOKEN_SAMPLE_LIMIT],
        },
        "stemming": {"algorithm": "Porter Stemmer", "sample": stem_samples(filtered)},
        "lemmatization": {"available": spacy_doc is not None, "sample": lemmatize_doc(spacy_doc)},
        "keywords": scientific_keywords(cleaned, max_keywords=max_keywords),
        "entities": entities,
        "tfidf": document_tfidf(filtered),
        "abstract_analysis": abstract_analysis,
        "capabilities": capabilities,
        "warnings": warnings,
    }
