import numpy as np
import pytest
from datetime import datetime, timezone
from pydantic import ValidationError
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database.session import Base, get_db
from app.core.config import settings
from app.main import create_app
from app.models.document import Document
from app.models.knowledge import KnowledgeRun
from app.models.nlp_analysis import NLPAnalysis
from app.models.semantic import SemanticChunk, SemanticIndexJob
from app.schemas.knowledge import KnowledgeExtractRequest
from app.services.knowledge import KnowledgeLLMValidationError, LLMFindingsOutput, _cooccurrence_edges, _valid_candidate, enrich_findings_with_ollama, normalize_concept, serialize_run, validate_knowledge_evidence, validate_llm_findings
from app.services.semantic.embeddings import model_version
from app.services.semantic.indexing import source_hash


def test_normalization_merges_safe_surface_variants_without_expanding_acronyms():
    assert normalize_concept("  Deep   Learning ") == "deep learning"
    assert normalize_concept("e\u0301") == normalize_concept("é")
    assert normalize_concept("real-time") == normalize_concept("real time")
    assert normalize_concept("neural networks") == normalize_concept("neural network")
    assert normalize_concept("technologies") == normalize_concept("technology")
    assert normalize_concept("Kubernetes") == "kubernetes"
    assert normalize_concept("series") == "series"
    assert normalize_concept("CNN") == "cnn"
    assert normalize_concept("CNN") != normalize_concept("convolutional neural network")


def test_knowledge_history_summary_omits_graph_payload():
    run = KnowledgeRun(
        id="history-run",
        document_ids=["paper-1"],
        source_fingerprints={},
        options={},
        status="completed",
        result={"concept_count": 4, "entity_count": 3, "graph": {"nodes": [{"id": "private-large-node-list"}], "edges": []}},
        created_at=datetime.now(timezone.utc),
    )

    summary = serialize_run(run, include_result=False)
    full = serialize_run(run, include_result=True)

    assert summary["summary"]["concept_count"] == 4
    assert "graph" not in summary["summary"]
    assert "private-large-node-list" not in str(summary)
    assert full["result"]["graph"]["nodes"][0]["id"] == "private-large-node-list"


def test_candidate_filter_drops_pdf_footer_noise_but_keeps_research_terms():
    assert not _valid_candidate("IEEE Access", set())
    assert not _valid_candidate("A Creative Commons Attribution", set())
    assert not _valid_candidate("https://creativecommons.org/licenses/by/4", set())
    assert not _valid_candidate("org/10", set())
    assert _valid_candidate("machine learning", set())
    assert _valid_candidate("big data", set())
    assert not _valid_candidate("international conference", set())
    assert not _valid_candidate("the copyright holder", set())
    assert not _valid_candidate("task", set())


def test_cooccurrence_relationship_is_passage_scoped_and_non_causal(monkeypatch):
    monkeypatch.setattr(settings, "knowledge_min_cooccurrence", 1)
    text = "Graph neural networks and attention mechanisms co-occur in this sentence."
    document = Document(id="paper", title="Paper", original_filename="paper.pdf", stored_filename="paper.pdf", file_path="paper.pdf", extracted_text_path="paper.json", file_size=1, page_count=1, extracted_text=text, processing_status="completed", upload_status="completed")
    chunk = SemanticChunk(chunk_id="chunk", document_id="paper", chunk_index=0, page_start=1, page_end=1, chunk_text=text, token_count=10, source_hash="hash", embedding_model="model", embedding_dimension=1, embedding=b"0", embedding_status="indexed")
    concepts = [{"id": "concept:graph neural network", "normalized_name": "graph neural network", "surface_forms": ["Graph neural networks"], "relevance_score": 0.8}, {"id": "concept:attention mechanism", "normalized_name": "attention mechanism", "surface_forms": ["attention mechanisms"], "relevance_score": 0.7}]
    evidence, order = {}, []
    edges = _cooccurrence_edges(concepts, [document], {"paper": [chunk]}, evidence, order)
    assert len(edges) == 1
    assert edges[0]["relationship_type"] == "co_occurs_with"
    assert "not causation" in edges[0]["explanation"]
    assert edges[0]["document_ids"] == ["paper"]
    assert any(item["page_start"] == 1 for item in evidence.values())


def test_evidence_validation_rejects_missing_association_source():
    document = Document(id="paper", title="Paper", original_filename="paper.pdf", stored_filename="paper.pdf", file_path="paper.pdf", extracted_text_path="paper.json", file_size=1, page_count=1, extracted_text="Graph neural network methods.", processing_status="completed", upload_status="completed")
    chunk = SemanticChunk(chunk_id="chunk", document_id="paper", chunk_index=0, page_start=1, page_end=1, chunk_text="Graph neural network methods.", token_count=4, source_hash="hash", embedding_model="model", embedding_dimension=1, embedding=b"0", embedding_status="indexed")
    invalid = {"evidence": [{"evidence_id": "K1", "document_id": "paper", "chunk_id": "chunk", "page_start": 1, "page_end": 1, "excerpt": "Graph neural network methods."}], "concepts": [{"id": "concept:graph neural network", "surface_forms": ["different phrase"], "evidence_ids": ["K1"]}], "graph": {"edges": []}}
    with pytest.raises(ValueError, match="does not contain"):
        validate_knowledge_evidence(invalid, [document], {"paper": [chunk]})


def test_evidence_validation_rejects_passage_outside_selected_source():
    document = Document(id="paper", title="Paper", original_filename="paper.pdf", stored_filename="paper.pdf", file_path="paper.pdf", extracted_text_path="paper.json", file_size=1, page_count=1, extracted_text="Graph neural network methods.", processing_status="completed", upload_status="completed")
    invalid = {"evidence": [{"evidence_id": "K1", "document_id": "other", "chunk_id": "missing", "page_start": 1, "page_end": 1, "excerpt": "Graph neural network methods."}], "concepts": [], "graph": {"edges": []}}
    with pytest.raises(ValueError, match="outside selected"):
        validate_knowledge_evidence(invalid, [document], {"paper": []})


def test_request_rejects_duplicate_documents_and_invalid_limits():
    with pytest.raises(ValidationError):
        KnowledgeExtractRequest(document_ids=["same", "same"])
    with pytest.raises(ValidationError):
        KnowledgeExtractRequest(minimum_document_frequency=21)
    assert KnowledgeExtractRequest(document_ids=["p1", "p2"]).maximum_concepts == 100


def test_llm_findings_require_known_evidence_and_cross_paper_support():
    evidence = {"K1": {"document_id": "p1", "excerpt": "The method reached 91% accuracy."},
                "K2": {"document_id": "p2", "excerpt": "The method reached 91% accuracy."}}
    output = LLMFindingsOutput.model_validate({"findings": [{"statement": "The method reached 91% accuracy.", "scope": "cross_paper", "evidence_ids": ["K1", "K2"]}]})
    assert validate_llm_findings(output, evidence)[0]["document_ids"] == ["p1", "p2"]
    fabricated = LLMFindingsOutput.model_validate({"findings": [{"statement": "A claim.", "scope": "paper_specific", "evidence_ids": ["K999"]}]})
    with pytest.raises(ValueError, match="unknown"):
        validate_llm_findings(fabricated, evidence)
    single_paper = LLMFindingsOutput.model_validate({"findings": [{"statement": "Both papers agree.", "scope": "cross_paper", "evidence_ids": ["K1"]}]})
    with pytest.raises(ValueError, match="two papers"):
        validate_llm_findings(single_paper, evidence)


def test_llm_findings_reject_unsupported_numbers():
    output = LLMFindingsOutput.model_validate({"findings": [{"statement": "The method achieved 99% accuracy.", "scope": "paper_specific", "evidence_ids": ["K1"]}]})
    with pytest.raises(ValueError, match="numeric"):
        validate_llm_findings(output, {"K1": {"document_id": "p1", "excerpt": "The method reached 91% accuracy."}})


def test_llm_validation_failure_keeps_safe_category_and_real_generation_duration(monkeypatch):
    monkeypatch.setattr("app.services.knowledge.generate", lambda *args, **kwargs: ('{"findings":[{"statement":"Both papers use the method.","scope":"cross_paper","evidence_ids":["K1"]}],"insufficient_evidence":false}', 1234.5))
    result = {"finding_candidates": [{"evidence_ids": ["K1"]}], "evidence": [{"evidence_id": "K1", "document_id": "p1", "page_start": 1, "page_end": 1, "excerpt": "The method is used."}]}
    with pytest.raises(KnowledgeLLMValidationError) as error:
        enrich_findings_with_ollama(result)
    assert error.value.category == "invalid_cross_paper_scope"
    assert error.value.generation_time_ms == 1234.5


def test_llm_malformed_json_is_categorized_without_leaking_response(monkeypatch):
    monkeypatch.setattr("app.services.knowledge.generate", lambda *args, **kwargs: ("not json", 400.0))
    result = {"finding_candidates": [{"evidence_ids": ["K1"]}], "evidence": [{"evidence_id": "K1", "document_id": "p1", "page_start": 1, "page_end": 1, "excerpt": "Evidence passage."}]}
    with pytest.raises(KnowledgeLLMValidationError) as error:
        enrich_findings_with_ollama(result)
    assert error.value.category == "malformed_structured_output"
    assert error.value.generation_time_ms == 400.0


def test_llm_optional_path_abstains_without_calling_model(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Ollama must not be called without finding candidates")
    monkeypatch.setattr("app.services.knowledge.generate", forbidden)
    assert enrich_findings_with_ollama({"finding_candidates": [], "evidence": []})["status"] == "insufficient_evidence"


def test_required_stage7_2_source_models_are_available():
    assert Document.__tablename__ == "documents"
    assert NLPAnalysis.__tablename__ == "nlp_analyses"
    assert SemanticIndexJob.__tablename__ == "semantic_index_jobs"
    assert SemanticChunk.__tablename__ == "semantic_chunks"


def test_knowledge_api_persists_evidence_grounded_run_and_excludes_cv(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{(tmp_path / 'knowledge.db').as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    texts = [
        "Abstract\nWe study graph neural networks. Methods\nOur graph neural networks use labeled data. Results\nResults show graph neural networks improve classification. Conclusion",
        "Abstract\nWe evaluate graph neural networks. Methods\nWe use graph neural networks on sensor records. Results\nResults show graph neural networks improve prediction. Conclusion",
    ]
    for number, text in enumerate(texts, start=1):
        identifier = f"paper-{number}"
        document = Document(id=identifier, title=f"Research paper {number}", original_filename=f"paper-{number}.pdf", stored_filename=f"paper-{number}.pdf", file_path=f"uploads/{identifier}.pdf", extracted_text_path=f"extracted_text/{identifier}.json", file_size=10, page_count=2, extracted_text=text, processing_status="completed", upload_status="completed", category="AI/ML")
        session.add(document)
        session.add(NLPAnalysis(id=f"nlp-{number}", document_id=identifier, status="completed_with_warnings", processing_version="nlp-v2", keywords=[{"term": "graph neural networks"}], tfidf={"terms": [{"term": "graph neural networks"}]}, technical_concepts=[{"text": "Graph Neural Networks", "count": 2, "contexts": ["Our graph neural networks use labeled data."]}], extracted_metadata={"author_keywords": ["graph neural networks"], "authors": "Researcher One", "publication_year": 2024, "authors_source": "pdf_metadata"}, sections=[{"name": "methods", "page_start": 1, "page_end": 2}], entities=[]))
        session.add(NLPAnalysis(id=f"old-nlp-{number}", document_id=identifier, status="completed", processing_version="nlp-v1", processed_at=datetime.now(timezone.utc), keywords=[{"term": "historical irrelevant keyword"}], tfidf={"terms": []}, entities=[]))
        digest = source_hash(text)
        session.add(SemanticIndexJob(document_id=identifier, status="indexed", embedding_model=model_version(), source_hash=digest, chunk_count=1))
        session.add(SemanticChunk(chunk_id=f"chunk-{number}", document_id=identifier, chunk_index=0, page_start=number, page_end=number, chunk_text=text, token_count=20, source_hash=digest, embedding_model=model_version(), embedding_dimension=2, embedding=np.asarray([1.0, 0.0], dtype="<f4").tobytes(), embedding_status="indexed"))
    cv_text = "Professional Summary\nEngineer\nTechnical Skills\nPython\nWork Experience\nProjects\nCertifications"
    session.add(Document(id="cv-1", title="CV", original_filename="cv.pdf", stored_filename="cv.pdf", file_path="uploads/cv.pdf", extracted_text_path="extracted_text/cv.json", file_size=10, page_count=1, extracted_text=cv_text, processing_status="completed", upload_status="completed"))
    session.commit()
    session.close()

    def override_db():
        db = factory()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr("app.services.knowledge.load_spacy_model", lambda: (None, "spaCy model unavailable in this unit test"))
    monkeypatch.setattr("app.api.knowledge.SessionLocal", factory)
    app = create_app(initialize_database=False)
    app.dependency_overrides[get_db] = override_db
    try:
        with TestClient(app) as client:
            candidates = client.get("/api/knowledge/candidates").json()["items"]
            assert sum(item["eligible"] for item in candidates) == 2
            rejected = client.post("/api/knowledge/extract", json={"document_ids": ["paper-1", "cv-1"]})
            assert rejected.status_code == 409
            accepted = client.post("/api/knowledge/extract", json={"document_ids": ["paper-1", "paper-2"], "minimum_document_frequency": 2})
            assert accepted.status_code == 202
            run_id = accepted.json()["run_id"]
            run = client.get(f"/api/knowledge/runs/{run_id}").json()
            assert run["status"] in {"completed", "completed_with_warnings"}
            assert run["is_stale"] is False
            result = run["result"]
            concept = next(item for item in result["concepts"] if item["normalized_name"] == "graph neural network")
            assert concept["document_frequency"] == 2
            assert "nlp_v2_technical_concept" in concept["source_types"]
            assert "nlp_v2_author_keyword" in concept["source_types"]
            assert "historical irrelevant keyword" not in str(result["concepts"])
            assert "Graph Neural Networks" in concept["surface_forms"]
            assert result["documents"][0]["publication_year"] == 2024
            assert result["documents"][0]["detected_sections"][0]["name"] == "methods"
            evidence = {item["evidence_id"]: item for item in result["evidence"]}
            assert {evidence[item]["document_id"] for item in concept["evidence_ids"]} == {"paper-1", "paper-2"}
            graph = client.get(f"/api/knowledge/runs/{run_id}/graph")
            assert graph.status_code == 200
            persisted_db = factory()
            persisted = persisted_db.get(KnowledgeRun, run_id)
            assert persisted is not None and persisted.result["papers_analyzed"] == 2
            persisted_db.close()
            update_db = factory()
            analysis = update_db.query(NLPAnalysis).filter_by(id="nlp-1").one()
            analysis.technical_concepts = [{"text": "changed technical concept"}]
            analysis.sections = [{"name": "updated section", "page_start": 1, "page_end": 1}]
            analysis.extracted_metadata = {"authors": "Updated author metadata"}
            update_db.commit()
            update_db.close()
            assert client.get(f"/api/knowledge/runs/{run_id}").json()["is_stale"] is True
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
