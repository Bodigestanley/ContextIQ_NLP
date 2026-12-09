import importlib.util
from types import SimpleNamespace

import pytest

from app.services.nlp.abstract_analysis import analyze_abstract
from app.services.nlp.entity_extraction import extract_entities
from app.services.nlp.keyword_extraction import extract_keywords
from app.services.nlp.lemmatization import lemmatize_doc
from app.services.nlp.pipeline import analyze_text
from app.services.nlp.preprocessing import normalize_text
from app.services.nlp.preprocessing import scientific_representation
from app.services.nlp.metadata_extraction import extract_metadata
from app.services.nlp.scientific_extraction import extract_scientific_entities, extract_technical_concepts, scientific_keywords
from app.services.nlp.spacy_support import load_spacy_model
from app.services.nlp.stemming import stem_samples
from app.services.nlp.stop_words import get_english_stop_words, remove_stop_words
from app.services.nlp.tfidf_analysis import corpus_tfidf, document_tfidf
from app.services.nlp.tokenization import tokenize_text


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("", ""),
        ("  \t  ", ""),
        ("A\r\nB\rC", "A\nB\nC"),
        ("cafe\u0301  β  IL-6", "café β IL-6"),
        ("a\x00b\x07c", "abc"),
        ("C++ and state-of-the-art p53 models.", "C++ and state-of-the-art p53 models."),
    ],
)
def test_text_normalization(source, expected):
    assert normalize_text(source) == expected


def test_scientific_normalization_joins_hyphenated_lines_and_expands_ligatures():
    assert normalize_text("Transfor-\nmer and ﬁne-tun-\ning.") == "Transformer and fine-tuning."
    assert normalize_text("Evidence [12–15] supports the result (Smith et al., 2021).") == "Evidence supports the result."


def test_scientific_representation_detects_numbered_sections_and_excludes_references():
    result = scientific_representation("Title\nAbstract\nShort abstract.\n\n1. Introduction\nBody evidence.\n2 Methodology\nMethods here.\nReferences\n[1] Citation noise.")
    assert {item["name"] for item in result["sections"]} >= {"abstract", "introduction", "methodology", "references"}
    assert "Body evidence" in result["text"]
    assert "Citation noise" not in result["text"]
    assert result["abstract_text"] == "Short abstract."


def test_scientific_representation_handles_inline_abstract_and_page_traceability():
    result = scientific_representation("", [
        {"page_number": 1, "text": "ABSTRACT—We propose a method.\n1 Introduction\nIntro text."},
        {"page_number": 2, "text": "2 Results\nEvaluation text.\n2"},
    ])
    assert "We propose a method." in result["abstract_text"]
    assert result["pages"][-1]["page_number"] == 2
    assert {row["name"] for row in result["sections"]} >= {"abstract", "introduction", "results"}


def test_duplicate_section_mentions_do_not_extend_heading_ranges_into_references():
    result = scientific_representation("", [
        {"page_number": 1, "text": "1 Introduction\nFirst page body."},
        {"page_number": 2, "text": "1 Introduction\nSecond page body.\nReferences\n[1] Citation record."},
        {"page_number": 3, "text": "[2] Another citation record."},
    ])
    intro = next(section for section in result["sections"] if section["name"] == "introduction")
    references = next(section for section in result["sections"] if section["name"] == "references")
    assert intro["page_start"] == intro["page_end"] == 1
    assert references["page_start"] == 2 and references["page_end"] == 3
    assert "Citation record" not in result["text"]


def test_section_parser_accepts_uncommon_numbered_headings_without_losing_names():
    result = scientific_representation("2 Evaluation Protocol\nEvaluation procedure.\n3.1 Threat Model\nThreat model text.")
    assert {section["name"] for section in result["sections"]} >= {"section_evaluation_protocol", "section_threat_model"}


def test_sentence_and_word_tokenization_counts():
    result = tokenize_text("The model works. IL-6 improves outcomes!")
    assert len(result["sentences"]) == 2
    assert "IL-6" in result["tokens"]
    assert len(result["tokens"]) == 6


def test_empty_tokenization_is_safe():
    assert tokenize_text("") == {"sentences": [], "tokens": [], "sentence_source": "nltk", "word_source": "nltk_treebank"}


def test_missing_punkt_uses_sentence_fallback(monkeypatch):
    import app.services.nlp.tokenization as module

    def unavailable(*args, **kwargs):
        raise LookupError("punkt_tab unavailable")

    monkeypatch.setattr(module, "sent_tokenize", unavailable)
    result = module.tokenize_text("One sentence. Another sentence.")
    assert result["sentence_source"] == "regex_fallback"
    assert result["word_source"] == "nltk_treebank"
    assert len(result["sentences"]) == 2


def test_stopword_filter_keeps_negation_and_acronyms():
    stop_set, source, warning = get_english_stop_words()
    filtered, removed = remove_stop_words(["the", "model", "not", "US", "or"], stop_set)
    assert source in {"nltk_english", "scikit_learn_fallback"}
    assert filtered == ["model", "not", "US"]
    assert removed == 2
    if source == "nltk_english":
        assert warning is None


def test_missing_nltk_stopwords_uses_local_fallback(monkeypatch):
    import app.services.nlp.stop_words as module

    def unavailable(_language):
        raise LookupError("stopwords data missing")

    monkeypatch.setattr(module.stopwords, "words", unavailable)
    words, source, warning = module.get_english_stop_words()
    filtered, _ = module.remove_stop_words(["the", "network"], words)
    assert source == "scikit_learn_fallback"
    assert warning and "missing" in warning
    assert filtered == ["network"]


def test_stemming_samples_are_representative_and_deduplicated():
    assert stem_samples(["studies", "studies", "running"]) == [
        {"original": "studies", "stem": "studi"},
        {"original": "running", "stem": "run"},
    ]
    assert stem_samples([]) == []


def test_keywords_are_ranked_with_frequency_and_stopwords_removed():
    keywords = extract_keywords(["the", "neural", "network", "neural", "network"], max_keywords=5)
    top_terms = {item["term"] for item in keywords if item["frequency"] == 2}
    assert top_terms == {"neural", "network"}
    assert keywords[0]["relative_frequency"] == pytest.approx(0.5)
    assert "the" not in {item["term"] for item in keywords}
    assert extract_keywords([], 5) == []


def test_single_document_tfidf_is_scoped_and_handles_empty_vocabulary():
    result = document_tfidf(["neural", "network", "neural"])
    assert result["scope"] == "document_level"
    assert result["terms"]
    assert document_tfidf([])["terms"] == []
    assert document_tfidf(["!!!"])["terms"] == []


def test_corpus_tfidf_is_relative_to_selected_documents():
    result = corpus_tfidf([
        {"document_id": "a", "title": "A", "tokens": ["neural", "network"]},
        {"document_id": "b", "title": "B", "tokens": ["graph", "network"]},
    ])
    assert result["scope"] == "corpus_relative"
    assert len(result["documents"]) == 2
    assert all(doc["terms"] for doc in result["documents"])
    assert corpus_tfidf([
        {"document_id": "a", "title": "A", "tokens": []},
        {"document_id": "b", "title": "B", "tokens": []},
    ])["documents"] == []


def test_abstract_detection_and_no_abstract_behavior():
    found = analyze_abstract(
        "Title\nAbstract\nWe propose a graph method for robust retrieval.\n\nIntroduction\nThe paper continues."
    )
    assert found["found"] is True
    assert found["word_count"] > 0
    assert found["key_terms"]
    assert found["objective_candidates"]
    absent = analyze_abstract("A paper without a labeled section. It discusses results.")
    assert absent["found"] is False
    assert absent["text"] is None
    assert analyze_abstract("")["status"] == "not_found"
    assert analyze_abstract("Abstract\n\nIntroduction\nText")["found"] is False


def test_lemmatization_and_entities_return_empty_when_model_missing(monkeypatch):
    import app.services.nlp.spacy_support as support

    monkeypatch.setattr(support, "load_spacy_model", lambda: (None, "model missing"))
    doc, error = support.process_with_spacy("research text")
    assert doc is None and error == "model missing"
    assert lemmatize_doc(doc) == []
    assert extract_entities(doc) == []


def test_real_spacy_integration_for_lemma_and_ner():
    if importlib.util.find_spec("en_core_web_sm") is None:
        pytest.skip("Install en_core_web_sm to run the real spaCy integration check")
    load_spacy_model.cache_clear()
    result = analyze_text(
        "Abstract\nMicrosoft researchers study neural networks in Paris in 2024. "
        "Microsoft researchers study neural networks in Paris in 2024.\n\nIntroduction\nThey are testing models."
    )
    assert result["capabilities"]["lemmatization"] is True
    assert {item["lemma"] for item in result["lemmatization"]["sample"]} >= {"study", "model"}
    microsoft = next(item for item in result["entities"] if item["text"] == "Microsoft")
    assert microsoft["label"] == "ORG"
    assert microsoft["count"] == 2
    assert microsoft["contexts"]


def test_pipeline_empty_and_scientific_input():
    empty = analyze_text("")
    assert empty["statistics"]["word_count"] == 0
    assert empty["keywords"] == []
    scientific = analyze_text("IL-6 and p53 regulate C++ systems; this is not removed.")
    assert scientific["statistics"]["word_count"] >= 8
    assert "IL-6" in scientific["tokenization"]["original_tokens_sample"]
    assert "p53" in scientific["tokenization"]["original_tokens_sample"]
    assert "not" in scientific["stop_words"]["filtered_tokens_sample"]
    assert scientific["metadata"]["title_source"] == "filename_fallback"
    assert scientific["sections"] == []


def test_metadata_fallback_does_not_invent_authors_or_publication_year():
    metadata = extract_metadata(title="paper-001", filename="paper-001.pdf", metadata={}, pages=[{"page_number": 1, "text": "A body without title or author metadata."}])
    assert metadata["title"] == "paper-001"
    assert metadata["title_source"] == "filename_fallback"
    assert metadata["authors"] is None
    assert metadata["publication_year"] is None
    assert metadata["publication_year_source"] == "unavailable"


def test_metadata_uses_first_page_title_authors_year_doi_and_author_keywords():
    metadata = extract_metadata(
        title="paper.pdf", filename="paper.pdf", metadata={}, category=None,
        pages=[{"page_number": 1, "text": "BERT: Pre-training of Deep Bidirectional Transformers for\nLanguage Understanding\nJacob Devlin\nMing-Wei Chang\nGoogle AI Language\nAbstract-We introduce BERT.\nIndex Terms-BERT, language models\nCopyright 2018 IEEE doi: 10.1234/example"}],
    )
    assert metadata["title"] == "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
    assert metadata["authors"] == "Jacob Devlin; Ming-Wei Chang"
    assert metadata["publication_year"] == 2018
    assert metadata["doi"] == "10.1234/example"
    assert "BERT" in metadata["author_keywords"]


def test_metadata_finds_title_after_body_first_page_layout_and_deduplicates_author_markers():
    metadata = extract_metadata(
        title="s10586-024-04509-0", filename="s10586-024-04509-0.pdf", metadata={}, category=None,
        pages=[{"page_number": 1, "text": (
            "Cluster Computing (2024) 27:9065\nhttps://doi.org/10.1007/s10586-024-04509-0\n"
            "IoT has evolved into a collection of customized solutions designed for specific purposes.\n"
            "1 Introduction\nThe Internet of Things is a network where intelligent objects communicate.\n"
            "Abstract\nThis paper reviews machine learning in IoT security.\n"
            "Keywords Internet of things; Machine learning\n"
            "Securing internet of things using machine and deep learning\nmethods: a survey\n"
            "Ali Ghaffari1,2,3 · Nasim Jelodari1 · Samira Pouralish1\n"
        )}],
    )
    assert metadata["title"] == "Securing internet of things using machine and deep learning methods: a survey"
    assert metadata["title_source"] == "first_page_text_inferred"
    assert metadata["authors"] == "Ali Ghaffari; Nasim Jelodari; Samira Pouralish"


def _mock_entity(text, label, context):
    return SimpleNamespace(text=text, label_=label, sent=SimpleNamespace(text=context))


def test_entity_postprocessing_filters_supported_scientific_mislabels_and_keeps_people_places():
    doc = SimpleNamespace(ents=[
        _mock_entity("Blockchain", "PERSON", "Blockchain technology secures the distributed network."),
        _mock_entity("Bitcoin", "PERSON", "Bitcoin transactions are stored in a distributed ledger."),
        _mock_entity("AI", "GPE", "Artificial intelligence (AI) supports intrusion detection."),
        _mock_entity("Fig", "PERSON", "Fig. 2 shows the system architecture."),
        _mock_entity("al", "PERSON", "Guo et al. describe the method."),
        _mock_entity("Microsoft", "ORG", "Microsoft researchers introduced the model."),
        _mock_entity("Jacob Devlin", "PERSON", "Jacob Devlin developed a bidirectional language model."),
        _mock_entity("Paris", "GPE", "Samples were collected in Paris."),
        _mock_entity("Blockchain", "PERSON", "Blockchain is the name of a fictional novel here."),
    ])
    entities, review = extract_scientific_entities(doc)
    kept = {(item["text"], item["label"]) for item in entities}
    assert ("Microsoft", "ORG") in kept
    assert ("Jacob Devlin", "PERSON") in kept
    assert ("Paris", "GPE") in kept
    assert ("Blockchain", "PERSON") in kept  # No technical-context cue: do not globally relabel.
    rejected = {(item["text"], item["reason"]) for item in review}
    assert ("AI", "technical_abbreviation_context") in rejected
    assert ("Fig", "citation_or_figure_fragment") in rejected
    assert ("al", "citation_or_figure_fragment") in rejected


def test_lowercase_blockchain_node_is_not_presented_as_named_entity():
    doc = SimpleNamespace(ents=[
        _mock_entity("node", "GPE", "The node calculates the block hash and transmits it to subsequent nodes."),
        _mock_entity("Alice", "PERSON", "Alice evaluated the blockchain node implementation."),
    ])
    entities, review = extract_scientific_entities(doc)
    assert all(item["text"].casefold() != "node" for item in entities)
    assert ("node", "technical_noun_not_named_entity") in {
        (item["text"], item["reason"]) for item in review
    }
    assert ("Alice", "PERSON") in {(item["text"], item["label"]) for item in entities}


def test_technical_noun_phrase_is_separated_from_organization_entities():
    sentence = "The Transformer architecture uses attention mechanisms."
    doc = SimpleNamespace(
        ents=[_mock_entity("Transformer", "ORG", sentence), _mock_entity("Microsoft", "ORG", "Microsoft researchers built the system.")],
        noun_chunks=[SimpleNamespace(text="the Transformer", sent=SimpleNamespace(text=sentence))],
    )
    entities, review = extract_scientific_entities(doc)
    assert ("Microsoft", "ORG") in {(item["text"], item["label"]) for item in entities}
    assert all(item["text"] != "Transformer" for item in entities)
    assert ("Transformer", "technical_noun_phrase_not_named_entity") in {
        (item["text"], item["reason"]) for item in review
    }


def test_keywords_drop_reference_boilerplate_and_preserve_phrases_and_acronyms():
    terms = scientific_keywords("The blockchain security framework improves smart contract analysis. The blockchain security framework evaluates smart contracts. https://example.org doi:10.1234/x")
    names = {item["term"] for item in terms}
    assert "https" not in names and "doi" not in names
    assert "blockchain security" in names
    assert "smart contract" in names


def test_plural_normalization_preserves_case_marked_acronym_variants():
    terms = scientific_keywords("CROF and CROFs provide cloud orchestration. CROFs were evaluated.")
    names = {item["term"] for item in terms}
    assert "crofs" in names


def test_technical_concepts_are_separate_context_supported_phrases():
    sentence = "The blockchain security framework uses AI for intrusion detection."
    chunk = SimpleNamespace(text="the blockchain security framework", sent=SimpleNamespace(text=sentence))
    doc = SimpleNamespace(noun_chunks=[chunk], ents=[_mock_entity("AI", "ORG", sentence)])
    concepts = extract_technical_concepts(doc)
    names = {item["text"] for item in concepts}
    assert "blockchain security framework" in names
    assert "AI" in names
    assert all(item["type"] == "technical_concept" for item in concepts)


def test_inline_abstract_and_absent_abstract_are_explicit():
    assert analyze_abstract("Abstract—We propose a graph method.\n1 Introduction\nBody.")["found"] is True
    missing = analyze_abstract("Introduction\nNo labeled abstract exists.")
    assert missing["found"] is False
    assert "not detected" in missing["message"].lower() or "no clearly labeled" in missing["message"].lower()


def test_pipeline_statistics_and_missing_model_capabilities(monkeypatch):
    import app.services.nlp.spacy_support as support

    result = analyze_text("Cats chase mice. Cats chase birds.")
    assert result["statistics"]["sentence_count"] == 2
    assert result["statistics"]["word_count"] == 6
    assert result["statistics"]["unique_word_count"] == 4
    monkeypatch.setattr(support, "load_spacy_model", lambda: (None, "spaCy test model unavailable"))
    degraded = analyze_text("A local fallback still extracts useful terms.")
    assert degraded["capabilities"]["lemmatization"] is False
    assert degraded["capabilities"]["named_entity_recognition"] is False
    assert any("spaCy" in item for item in degraded["warnings"])
