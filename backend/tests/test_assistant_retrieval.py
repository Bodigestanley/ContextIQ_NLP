from types import SimpleNamespace

from app.services import assistant_retrieval


def chunk(identifier, text, start, end, document_id="paper"):
    return SimpleNamespace(chunk_id=identifier, document_id=document_id, chunk_index=start, page_start=start, page_end=end, chunk_text=text, source_hash="unchanged")


def test_objective_intent_expansion_and_section_relevance_promote_abstract_evidence(monkeypatch):
    objective = chunk("objective", "We propose the Transformer, a model architecture relying entirely on attention and dispensing with recurrence.", 2, 2)
    references = chunk("references", "References [1] A bibliometric analysis of zero trust in IoT. DOI: 10.1111/example.", 13, 15)
    captured = {}
    monkeypatch.setattr(assistant_retrieval, "retrieve_chunks", lambda query, db, **kwargs: (
        [(0.60, references, "Attention Is All You Need"), (0.54, objective, "Attention Is All You Need")], 12.0,
    ))
    monkeypatch.setattr(assistant_retrieval, "_section_preferences", lambda db, ids: {
        "paper": [
            {"name": "introduction", "page_start": 2, "page_end": 2},
            {"name": "references", "page_start": 10, "page_end": 15},
        ]
    })
    rows, elapsed, timings = assistant_retrieval.retrieve_assistant_chunks(
        "What is the main objective of Attention Is All You Need?", object(),
        document_ids=["paper"], top_k=5, minimum_similarity=0.25, intent="objective",
    )
    assert rows[0][1].chunk_id == "objective"
    assert elapsed >= 0 and timings["embedding_and_semantic_ms"] == 12.0


def test_method_and_results_intents_are_deterministic():
    assert assistant_retrieval.detect_question_intent("What is the objective?") == "objective"
    assert assistant_retrieval.detect_question_intent("Describe the methodology and architecture") == "methodology"
    assert assistant_retrieval.detect_question_intent("What dataset and benchmark results are reported?") == "results"
    assert assistant_retrieval.detect_question_intent("What are future work limitations?") == "future_work"
    assert assistant_retrieval.detect_question_intent("How do the papers differ?", multiple_papers=True) == "comparison"


def test_metadata_and_answer_strategy_classification_is_question_dependent():
    cases = [
        ("Who are the authors?", False, "authors", "direct_metadata"),
        ("What is the paper title?", False, "title", "direct_metadata"),
        ("What DOI is printed on the paper?", False, "doi", "direct_metadata"),
        ("What is the paper's abstract?", False, "abstract", "direct_metadata"),
        ("What is the stated objective?", False, "objective", "extractable_fact"),
        ("How do these two methods differ?", True, "comparison", "multi_paper"),
        ("Explain how the findings relate to the dataset choices.", False, "results", "complex_synthesis"),
    ]
    for question, multi, expected_intent, expected_strategy in cases:
        intent = assistant_retrieval.detect_question_intent(question, multiple_papers=multi)
        assert intent == expected_intent
        assert assistant_retrieval.classify_response_strategy(question, multiple_papers=multi, intent=intent) == expected_strategy


def test_named_titles_are_removed_from_query_but_topic_terms_are_retained():
    titles = [
        "Dissecting zero trust: research landscape and its implementation in IoT",
        "A Machine Learning Security Framework for Iot Systems",
    ]
    query = assistant_retrieval.remove_resolved_titles(
        "Compare the security focus of Dissecting zero trust: research landscape and its implementation in IoT with A Machine Learning Security Framework for Iot Systems.",
        titles,
    )
    assert "security focus" in query
    assert "zero trust" in query and "iot" in query and "machine learning" in query
    assert "implementation" not in query and "landscape" not in query


def test_single_title_query_drops_title_boilerplate_and_preserves_question_intent():
    query = assistant_retrieval.remove_resolved_titles(
        "What is the main objective of the research paper Attention Is All You Need?",
        ["Attention Is All You Need"],
    )
    assert "objective" in query and "attention" in query
    assert "need" not in query and "you" not in query


def test_duplicate_or_near_duplicate_passages_are_removed():
    original = chunk("a", "Alpha beta gamma delta epsilon zeta eta theta iota kappa.", 1, 1)
    duplicate = chunk("b", "Alpha beta gamma delta epsilon zeta eta theta iota kappa.", 2, 2)
    other = chunk("c", "A different passage describes another method.", 3, 3)
    rows = assistant_retrieval._deduplicate([(0.9, original, "P"), (0.8, duplicate, "P"), (0.7, other, "P")])
    assert [row[1].chunk_id for row in rows] == ["a", "c"]
