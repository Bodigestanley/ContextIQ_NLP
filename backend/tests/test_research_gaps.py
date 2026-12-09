import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from app.database.session import Base, get_db
from app.main import create_app
from app.models.document import Document
from app.models.nlp_analysis import NLPAnalysis
from app.models.research_gap import ResearchGapRun
from app.models.semantic import SemanticChunk, SemanticIndexJob
from app.schemas.research_gaps import ResearchGapAnalyzeRequest
from app.services.research_gaps import (
    _category,
    _candidate_groups,
    _counterevidence,
    _extract_passage_candidates,
    _heading_sections,
    _rank_score,
    _validate_result,
    analyze_research_gaps,
)
from app.services.semantic.embeddings import model_version
from app.services.semantic.indexing import source_hash


def _fixture(tmp_path, texts):
    engine = create_engine(f"sqlite:///{(tmp_path / 'gaps.db').as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    db = factory()
    for index, text in enumerate(texts):
        identifier = f"paper-{index + 1}"
        digest = source_hash(text)
        db.add(Document(id=identifier, title=f"Research paper {index + 1}", original_filename=f"paper-{index + 1}.pdf", stored_filename=f"paper-{index + 1}.pdf", file_path=f"uploads/{identifier}.pdf", extracted_text_path=f"text/{identifier}.json", file_size=30, page_count=2, extracted_text=text, processing_status="completed", upload_status="completed", metadata_json="{}"))
        db.add(NLPAnalysis(id=f"nlp-{index + 1}", document_id=identifier, status="completed", processing_version="nlp-v2", keywords=[{"term": "intrusion detection"}, {"term": "dataset evaluation"}, {"term": "blockchain IoT"}], technical_concepts=[{"name": "intrusion detection"}], sections=[], extracted_metadata={}, abstract_analysis={"status": "detected"}, entities=[]))
        db.add(SemanticIndexJob(document_id=identifier, status="indexed", embedding_model=model_version(), source_hash=digest, chunk_count=1))
        vector = np.zeros(384, dtype=np.float32)
        vector[0] = 1.0
        db.add(SemanticChunk(chunk_id=f"chunk-{index + 1}", document_id=identifier, chunk_index=0, page_start=index + 1, page_end=index + 1, chunk_text=text, token_count=50, source_hash=digest, embedding_model=model_version(), embedding_dimension=384, embedding=vector.astype("<f4").tobytes(), embedding_status="indexed"))
    db.add(Document(id="cv-one", title="CV", original_filename="cv.pdf", stored_filename="cv.pdf", file_path="uploads/cv.pdf", extracted_text_path="text/cv.json", file_size=10, page_count=1, extracted_text="Professional Summary\nTechnical Skills\nWork Experience\nCertifications", processing_status="completed", upload_status="completed", metadata_json="{}"))
    db.commit()
    db.close()
    return engine, factory


def _app(factory, monkeypatch):
    def override_db():
        db = factory()
        try:
            yield db
        finally:
            db.close()
    monkeypatch.setattr("app.api.research_gaps.SessionLocal", factory)
    app = create_app(initialize_database=False)
    app.dependency_overrides[get_db] = override_db
    return app


def _sample_texts():
    return [
        "Abstract\nIntroduction\nThis study evaluates intrusion detection methods using network traffic.\nLimitations\nOur evaluation is limited by the small dataset used for intrusion detection.\nFuture Work\nWe plan to test the approach on additional network conditions in future work.",
        "Introduction\nBlockchain and IoT devices are studied in connected environments.\nOpen Challenges\nIntegration between blockchain and IoT remains an open challenge for secure devices.",
        "Discussion\nIntegration between blockchain and IoT remains an open challenge in secure network devices.\nReferences\nFuture work should test all methods using invented benchmark results."
    ]


def test_request_bounds_and_duplicate_document_ids():
    with pytest.raises(ValueError):
        ResearchGapAnalyzeRequest(document_ids=["paper-1", "paper-1"])
    with pytest.raises(ValueError):
        ResearchGapAnalyzeRequest(maximum_candidates=21)
    with pytest.raises(ValueError):
        ResearchGapAnalyzeRequest(minimum_evidence=6)


def test_section_cues_classify_authored_future_limitations_and_integration():
    assert _category("We plan to test this approach in future work.", "future_work") == ("future_research_opportunity", "author_stated_future_work")
    assert _category("Our evaluation is limited by the small dataset.", "limitations") == ("dataset_evaluation_gap", "author_stated_limitation")
    assert _category("The ma- jor limitation is that standard language models are unidirectional.", "abstract") == ("methodological_gap", "author_stated_limitation")
    assert _category("Integration between blockchain and IoT remains an open challenge.", "discussion") == ("technology_integration_opportunity", "author_stated_unresolved_challenge")
    assert _category("One goal was to break the limitations of an older currency.", "background") is None


def test_negated_gap_and_outline_or_reference_noise_are_rejected():
    assert _category("No limitations were identified in the evaluation.", "discussion") is None
    assert _category("In this section we discuss future research directions.", "discussion") is None
    assert _category("Future work should test this system.", "references") is None
    assert _category("Inter-national Workshop on Open Problems in Network.", "open_challenges") is None
    assert _category("Qureshi A, Megías Jiménez D. Blockchain-based multimedia content protection: review and open challenges.", "open_challenges") is None


def test_candidate_deduplication_merges_same_paper_rephrasings():
    base = {"category": "methodological_gap", "document_id": "p1", "document_title": "Paper", "sentence": "The lack of explainability in AI cybersecurity limits trust and adoption.", "chunk": None}
    similar = {**base, "sentence": "Lack of explainability in AI driven cybersecurity limits trust and adoption in critical settings."}
    groups = _candidate_groups([base, similar])
    assert len(groups) == 1 and len(groups[0]) == 2


def test_candidate_grouping_keeps_distinct_research_domains_separate():
    base = {"category": "methodological_gap", "document_id": "p1", "document_title": "Paper", "sentence": "Small datasets limit evaluation of IoT security systems.", "chunk": None}
    other = {**base, "document_id": "p2", "sentence": "Small datasets limit evaluation of blockchain consensus systems."}
    groups = _candidate_groups([base, other])
    assert len(groups) == 2


def test_outline_future_work_and_running_headers_do_not_create_candidates():
    doc = Document(id="p1", title="Paper", original_filename="paper.pdf", stored_filename="paper.pdf", file_path="", extracted_text_path="", file_size=1, page_count=1, extracted_text="", processing_status="completed")
    chunk = SemanticChunk(chunk_id="c1", document_id="p1", chunk_index=0, page_start=1, page_end=1, chunk_text="Cybersecurity (2024) 7:20 In the subsequent sections, we will explore the key threats and zero trust solutions of IoT.\n", token_count=20, source_hash="", embedding_model="", embedding_dimension=1, embedding=b"0"*4, embedding_status="indexed")
    assert _extract_passage_candidates([doc], {"p1": [chunk]}) == []


def test_nlp_v2_sections_exclude_reference_candidates_but_keep_mixed_page_conclusion():
    doc = Document(id="p1", title="Paper", original_filename="paper.pdf", stored_filename="paper.pdf", file_path="", extracted_text_path="", file_size=1, page_count=1, extracted_text="", processing_status="completed")
    chunk = SemanticChunk(chunk_id="c1", document_id="p1", chunk_index=0, page_start=2, page_end=2, chunk_text="Conclusion\nOur evaluation remains limited by a small dataset for IoT security.\nReferences\n[1] Future research is required to evaluate blockchain systems.", token_count=25, source_hash="", embedding_model="", embedding_dimension=1, embedding=b"0"*4, embedding_status="indexed")
    analysis = NLPAnalysis(id="n1", document_id="p1", status="completed", processing_version="nlp-v2", sections=[{"name": "conclusion", "page_start": 2, "page_end": 2}, {"name": "references", "page_start": 2, "page_end": 2}])
    rows = _extract_passage_candidates([doc], {"p1": [chunk]}, {"p1": analysis})
    assert any("small dataset" in row["sentence"].lower() for row in rows)
    assert not any("blockchain systems" in row["sentence"].lower() for row in rows)


def test_priority_score_renormalizes_missing_components_without_imputation():
    row = {"document_id": "p1", "evidence_type": "author_stated_future_work"}
    score, detail = _rank_score([row], "future_research_opportunity", [], 1, None)
    assert detail["components_0_to_100"]["reported_limitation_support"] is None
    assert detail["components_0_to_100"]["corpus_coverage_gap"] is None
    assert detail["components_0_to_100"]["semantic_relevance"] is None
    assert detail["components_0_to_100"]["future_work_support"] == 100
    assert score == pytest.approx((41.67 * 0.35 + 100 * 0.10) / 0.45, abs=0.02)


def test_citation_validation_rejects_wrong_page_and_unselected_document():
    chunk = SemanticChunk(chunk_id="chunk-1", document_id="paper-1", chunk_index=0, page_start=1, page_end=1, chunk_text="A supported passage.", token_count=4, source_hash="", embedding_model="", embedding_dimension=1, embedding=b"0" * 4, embedding_status="indexed")
    valid = {"evidence": [{"evidence_id": "G1", "document_id": "paper-1", "chunk_id": "chunk-1", "page_start": 1, "page_end": 1, "excerpt": "A supported passage."}], "candidates": [{"category": "methodological_gap", "evidence_ids": ["G1"], "related_document_ids": ["paper-1"]}]}
    assert _validate_result(valid, {"paper-1"}, {"paper-1": [chunk]})
    wrong_page = {**valid, "evidence": [{**valid["evidence"][0], "page_start": 2}]}
    assert not _validate_result(wrong_page, {"paper-1"}, {"paper-1": [chunk]})
    assert not _validate_result(valid, {"paper-2"}, {"paper-2": []})


def test_semantic_retrieval_labels_counter_signals_as_potential_only():
    source_vector = np.asarray([1.0, 0.0], dtype=np.float32)
    counter_vector = np.asarray([0.99, 0.1], dtype=np.float32)
    counter_vector /= np.linalg.norm(counter_vector)
    source = SemanticChunk(chunk_id="source", document_id="paper-1", chunk_index=0, page_start=1, page_end=1, chunk_text="Our evaluation is limited by a small dataset for intrusion detection.", token_count=12, source_hash="", embedding_model="", embedding_dimension=2, embedding=source_vector.astype("<f4").tobytes(), embedding_status="indexed")
    counter = SemanticChunk(chunk_id="counter", document_id="paper-2", chunk_index=0, page_start=4, page_end=4, chunk_text="However, this approach did not generalize to intrusion detection data.", token_count=12, source_hash="", embedding_model="", embedding_dimension=2, embedding=counter_vector.astype("<f4").tobytes(), embedding_status="indexed")
    doc1 = Document(id="paper-1", title="Source Paper", original_filename="p1.pdf", stored_filename="p1.pdf", file_path="", extracted_text_path="", file_size=1, page_count=1, extracted_text="", processing_status="completed")
    doc2 = Document(id="paper-2", title="Counter Paper", original_filename="p2.pdf", stored_filename="p2.pdf", file_path="", extracted_text_path="", file_size=1, page_count=1, extracted_text="", processing_status="completed")
    row = {"document_id": "paper-1", "chunk_id": "source", "chunk": source, "sentence": source.chunk_text}
    evidence, seen = [], {}
    counter_ids, contextual = _counterevidence([row], {"paper-1": [source], "paper-2": [counter]}, evidence, seen, {"paper-1": doc1, "paper-2": doc2})
    assert counter_ids and not contextual
    assert evidence[-1]["evidence_type"] == "potential_counterevidence"
    assert evidence[-1]["page_start"] == 4


def test_counterevidence_never_comes_from_same_primary_paper():
    vector = np.asarray([1.0, 0.0], dtype=np.float32)
    source = SemanticChunk(chunk_id="source", document_id="paper-1", chunk_index=0, page_start=1, page_end=1, chunk_text="Our evaluation is limited by a small dataset for intrusion detection.", token_count=12, source_hash="", embedding_model="", embedding_dimension=2, embedding=vector.astype("<f4").tobytes(), embedding_status="indexed")
    related = SemanticChunk(chunk_id="related", document_id="paper-1", chunk_index=1, page_start=2, page_end=2, chunk_text="However, this approach did not generalize to intrusion detection data.", token_count=12, source_hash="", embedding_model="", embedding_dimension=2, embedding=vector.astype("<f4").tobytes(), embedding_status="indexed")
    doc = Document(id="paper-1", title="Paper", original_filename="p.pdf", stored_filename="p.pdf", file_path="", extracted_text_path="", file_size=1, page_count=2, extracted_text="", processing_status="completed")
    row = {"document_id": "paper-1", "chunk_id": "source", "chunk": source, "sentence": source.chunk_text}
    evidence, seen = [], {}
    counter_ids, context = _counterevidence([row], {"paper-1": [source, related]}, evidence, seen, {"paper-1": doc})
    assert counter_ids == [] and context == []


def test_api_excludes_cv_persists_evidence_and_keeps_database_rows(tmp_path, monkeypatch):
    engine, factory = _fixture(tmp_path, _sample_texts())
    app = _app(factory, monkeypatch)
    try:
        with TestClient(app) as client:
            candidates = client.get("/api/research-gaps/candidates").json()["items"]
            assert sum(item["eligible"] for item in candidates) == 3
            assert any(item["document_id"] == "cv-one" and not item["eligible"] for item in candidates)
            before_db = factory()
            before = before_db.scalar(select(func.count()).select_from(Document))
            before_db.close()
            response = client.post("/api/research-gaps/analyze", json={})
            assert response.status_code == 202
            run = client.get(f"/api/research-gaps/runs/{response.json()['run_id']}").json()
            assert run["status"] == "completed" and not run["is_stale"]
            result = run["result"]
            assert result["candidate_count"] > 0
            assert result["evidence_validation"]["all_references_resolve_to_selected_current_chunks"]
            assert all(item["document_id"] != "cv-one" for item in result["evidence"])
            assert any(item["category"] == "future_research_opportunity" for item in result["candidates"])
            assert any(item["category"] == "technology_integration_opportunity" and len(item["related_document_ids"]) >= 2 for item in result["candidates"])
            assert all("global novelty claim" in " ".join(item["limitations_and_uncertainty"]).lower() for item in result["candidates"])
            after_db = factory()
            assert after_db.scalar(select(func.count()).select_from(Document)) == before
            assert after_db.scalar(select(func.count()).select_from(ResearchGapRun)) == 1
            after_db.close()
            assert client.get("/api/research-gaps/runs").json()["items"]
            assert client.post("/api/research-gaps/analyze", json={"include_llm_refinement": True}).status_code == 422
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_insufficient_single_paper_corpus_returns_no_fake_candidate(tmp_path, monkeypatch):
    engine, factory = _fixture(tmp_path, ["Introduction\nA study explores computing systems in a local experimental context without explicit future work or stated limitations."])
    app = _app(factory, monkeypatch)
    try:
        with TestClient(app) as client:
            response = client.post("/api/research-gaps/analyze", json={"document_ids": ["paper-1"]})
            run = client.get(f"/api/research-gaps/runs/{response.json()['run_id']}").json()
            assert run["status"] == "completed_with_warnings"
            assert run["result"]["candidate_count"] == 0
            assert "does not mean no research gaps exist" in run["result"]["summary"]
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_empty_corpus_and_stale_source_handling(tmp_path, monkeypatch):
    engine, factory = _fixture(tmp_path, _sample_texts()[:1])
    app = _app(factory, monkeypatch)
    try:
        with TestClient(app) as client:
            assert client.post("/api/research-gaps/analyze", json={"document_ids": []}).status_code == 409
            response = client.post("/api/research-gaps/analyze", json={"document_ids": ["paper-1"]})
            run_id = response.json()["run_id"]
            db = factory()
            doc = db.get(Document, "paper-1")
            doc.extracted_text += " Changed source text."
            db.commit(); db.close()
            assert client.get(f"/api/research-gaps/runs/{run_id}").json()["is_stale"] is True
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
