import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from app.database.session import Base, get_db
from app.main import create_app
from app.models.document import Document
from app.models.nlp_analysis import NLPAnalysis
from app.models.semantic import SemanticChunk, SemanticIndexJob
from app.models.trends import TrendRun
from app.schemas.trends import TrendAnalyzeRequest
from app.services.semantic.embeddings import model_version
from app.services.semantic.indexing import source_hash
from app.services.trends import _analysis_model_text, _build_vectorizer, _canonical_term_map, _document_vectors, _prepare_document_text, _stop_words, _year_for_document


def _database(tmp_path, texts):
    engine = create_engine(f"sqlite:///{(tmp_path / 'trends.db').as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    vectors = ([1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.0, 0.7, 0.71414284], [0.2, 0.9, 0.38729833])
    for index, text in enumerate(texts):
        identifier = f"paper-{index + 1}"
        document = Document(id=identifier, title=f"Research paper {index + 1}", original_filename=f"paper-{index + 1}.pdf", stored_filename=f"paper-{index + 1}.pdf", file_path=f"uploads/{identifier}.pdf", extracted_text_path=f"extracted_text/{identifier}.json", file_size=20, page_count=3, extracted_text=text, processing_status="completed", upload_status="completed", category=("AI/ML", "Cloud", "Security", "AI/ML")[index % 4], metadata_json="{}")
        session.add(document)
        session.add(NLPAnalysis(id=f"nlp-{index + 1}", document_id=identifier, status="completed", processing_version="nlp-v2", keywords=[{"term": "attention mechanism"}, {"term": "cloud scheduling"}], technical_concepts=[{"name": "attention mechanism"}], sections=[], extracted_metadata={}, abstract_analysis={"status": "detected"}, entities=[]))
        digest = source_hash(text)
        session.add(SemanticIndexJob(document_id=identifier, status="indexed", embedding_model=model_version(), source_hash=digest, chunk_count=1))
        vector = np.zeros(384, dtype=np.float32)
        vector[:3] = np.asarray(vectors[index], dtype=np.float32)
        vector /= np.linalg.norm(vector)
        session.add(SemanticChunk(chunk_id=f"chunk-{index + 1}", document_id=identifier, chunk_index=0, page_start=1, page_end=1, chunk_text=text, token_count=40, source_hash=digest, embedding_model=model_version(), embedding_dimension=384, embedding=vector.astype("<f4").tobytes(), embedding_status="indexed"))
    cv = "Professional Summary\nEngineer\nTechnical Skills\nPython\nWork Experience\nProjects\nCertifications"
    session.add(Document(id="cv-one", title="CV", original_filename="cv.pdf", stored_filename="cv.pdf", file_path="uploads/cv.pdf", extracted_text_path="extracted_text/cv.json", file_size=8, page_count=1, extracted_text=cv, processing_status="completed", upload_status="completed", metadata_json="{}"))
    session.commit()
    session.close()
    return engine, factory


def _texts():
    return [
        "Abstract\nPublished online: 8 May 2020\nIntroduction\nTransformer attention models represent language sequences with contextual representations and encoder layers. Neural attention improves machine translation quality.\nMethods\nWe evaluate transformer attention on translation datasets with an encoder decoder architecture.\nResults\nExperiments show attention models improve sequence translation.\nConclusion\nAttention mechanisms support language processing.",
        "Abstract\nIntroduction\nCloud scheduling algorithms allocate Kubernetes workloads across computing nodes. Cluster resource utilization and container placement are measured with scheduling policies.\nMethods\nWe evaluate Kubernetes scheduling strategies using a simulated cluster and benchmark workloads.\nResults\nResults show scheduler policies change resource utilization.\nConclusion\nCloud workload placement remains important. References\nSmith 2021 attention model.",
        "Abstract\nPublished online: 15 June 2024\nIntroduction\nCybersecurity intrusion detection models classify malicious network traffic using machine learning features. IoT devices face attack risks across connected networks.\nMethods\nWe evaluate intrusion detection on network traffic datasets.\nResults\nExperiments show machine learning improves attack detection.\nConclusion\nSecurity monitoring can detect threats. References\nJones 2018 model.",
    ]


def test_nlp_keywords_do_not_unstop_function_words_or_boilerplate():
    analysis = NLPAnalysis(keywords=[{"term": "the and values"}, {"term": "blockchain security"}], technical_concepts=[])
    words, _, _ = _stop_words({"paper": analysis})
    assert {"the", "and", "values"}.issubset(words)
    assert "blockchain" not in words
    assert "security" not in words


def test_topic_labels_restore_acronym_casing_from_nlp_v2():
    analysis = NLPAnalysis(keywords=[{"term": "CROFs"}], technical_concepts=[{"name": "IoT"}])
    assert _canonical_term_map({"paper": analysis}) == {"crofs": "CROFs", "iot": "IoT"}


def _app_with_factory(factory, monkeypatch):
    def override_db():
        db = factory()
        try:
            yield db
        finally:
            db.close()
    monkeypatch.setattr("app.api.trends.SessionLocal", factory)
    app = create_app(initialize_database=False)
    app.dependency_overrides[get_db] = override_db
    return app


def test_request_bounds_and_duplicate_document_ids():
    with pytest.raises(ValidationError):
        TrendAnalyzeRequest(document_ids=["p1", "p1"])
    with pytest.raises(ValidationError):
        TrendAnalyzeRequest(topic_count=13)
    with pytest.raises(ValidationError):
        TrendAnalyzeRequest(top_term_count=4)
    assert TrendAnalyzeRequest(document_ids=["p1", "p2"]).topic_count is None


def test_reference_trimming_and_empty_tfidf_vocabulary():
    source = "Paper title about transformer attention\nAuthors and university front matter\nAbstract\n" + ("Transformer attention research language model. " * 18) + "\nReferences\nSmith 2020 transformer systems"
    cleaned, removed, front_removed = _prepare_document_text(source, "Transformer attention paper")
    assert removed and front_removed and "Smith" not in cleaned and "university front matter" not in cleaned
    doc = Document(id="empty", title="empty", original_filename="empty.pdf", stored_filename="empty.pdf", file_path="", extracted_text_path="", file_size=1, page_count=1, extracted_text="the and is of to in for with", processing_status="completed")
    _, matrix, _, _, _, _, _ = _build_vectorizer([doc])
    assert matrix is None


def test_inline_abstract_heading_trims_pdf_author_front_matter():
    source = "Received 2020\nA Research Title\nMIL OUD AUTHOR\nUniversity affiliation\nABSTRACT Internet of Things security uses device attestation and threat detection.\n" + ("Device security evidence. " * 20)
    cleaned, _, front_removed = _prepare_document_text(source, "A Research Title")
    assert front_removed
    assert "MIL OUD AUTHOR" not in cleaned
    assert "University affiliation" not in cleaned
    assert "device attestation" in cleaned


def test_year_requires_source_publication_cue_and_preserves_unknown():
    doc = Document(id="year-paper", title="Year Paper", original_filename="year.pdf", stored_filename="year.pdf", file_path="", extracted_text_path="", file_size=1, page_count=2, extracted_text="", processing_status="completed", metadata_json="{}")
    chunk = SemanticChunk(chunk_id="year-chunk", document_id=doc.id, chunk_index=0, page_start=1, page_end=1, chunk_text="Published online: 8 May 2020\nIn 2018 the cited model was introduced.", token_count=20, source_hash="", embedding_model="", embedding_dimension=1, embedding=b"0" * 4, embedding_status="indexed")
    evidence, seen = [], {}
    year = _year_for_document(doc, [chunk], evidence, seen)
    assert year["year"] == 2020 and year["source_type"] == "explicit_publication_date"
    assert year["evidence_id"] and evidence[0]["page_start"] == 1
    chunk.chunk_text = "The introduction cites a model from 2018."
    unknown = _year_for_document(doc, [chunk], [], {})
    assert unknown["year"] is None and unknown["source_type"] == "not_found"


def test_copyright_and_pdf_metadata_citation_years_remain_uncertain():
    doc = Document(id="year-paper", title="Year Paper", original_filename="year.pdf", stored_filename="year.pdf", file_path="", extracted_text_path="", file_size=1, page_count=1, extracted_text="", processing_status="completed", metadata_json="{}")
    chunk = SemanticChunk(chunk_id="year-chunk", document_id=doc.id, chunk_index=0, page_start=1, page_end=1, chunk_text="Copyright 2020 Publisher. The work was submitted for review.", token_count=11, source_hash="", embedding_model="", embedding_dimension=1, embedding=b"0" * 4, embedding_status="indexed")
    analysis = NLPAnalysis(id="nlp", document_id=doc.id, status="completed", processing_version="nlp-v2", extracted_metadata={"publication_year": 2018, "publication_year_source": "pdf_metadata_citation"})
    year = _year_for_document(doc, [chunk], [], {}, analysis)
    assert year["year"] is None and year["confidence"] == "uncertain" and year["candidate_year"] == 2018
    analysis.extracted_metadata = {}
    year = _year_for_document(doc, [chunk], [], {}, analysis)
    assert year["year"] is None and year["source_type"] == "uncertain_copyright_year"


def test_nlp_v2_reference_page_mapping_preserves_mixed_page_conclusion(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from app.services import trends
    page_file = tmp_path / "paper.json"
    page_file.write_text(json.dumps({"pages": [{"page_number": 1, "text": "Abstract\nAttention improves the system.\n"}, {"page_number": 2, "text": "Conclusion\nOur evaluation remains limited under the small dataset.\nReferences\n[1] Prior model results."}]}), encoding="utf-8")
    monkeypatch.setattr(trends, "safe_storage_path", lambda _: page_file)
    doc = Document(id="mixed", title="Mixed research paper", original_filename="mixed.pdf", stored_filename="mixed.pdf", file_path="", extracted_text_path="page.json", file_size=1, page_count=2, extracted_text="", processing_status="completed", metadata_json="{}")
    analysis = NLPAnalysis(id="nlp", document_id=doc.id, status="completed", processing_version="nlp-v2", sections=[{"name": "conclusion", "page_start": 2, "page_end": 2}, {"name": "references", "page_start": 2, "page_end": 2}])
    cleaned, references_removed, _, provenance = _analysis_model_text(doc, analysis)
    assert "Our evaluation remains limited" in cleaned
    assert "Prior model results" not in cleaned
    assert references_removed and provenance == "nlp_v2_page_sections"


def test_document_embedding_mean_reports_documents_with_missing_vectors():
    doc = Document(id="no-vector", title="No vector", original_filename="n.pdf", stored_filename="n.pdf", file_path="", extracted_text_path="", file_size=1, page_count=1, extracted_text="", processing_status="completed")
    ids, vectors, errors = _document_vectors([doc], {doc.id: []})
    assert ids == [] and vectors.size == 0 and "no_valid_indexed_chunks" in errors[doc.id]


def test_trend_api_real_algorithms_reproducibility_evidence_and_cv_exclusion(tmp_path, monkeypatch):
    engine, factory = _database(tmp_path, _texts())
    app = _app_with_factory(factory, monkeypatch)
    try:
        with TestClient(app) as client:
            candidates = client.get("/api/trends/candidates").json()["items"]
            assert sum(item["eligible"] for item in candidates) == 3
            assert any(item["document_id"] == "cv-one" and not item["eligible"] for item in candidates)
            assert client.post("/api/trends/analyze", json={"document_ids": ["paper-1", "paper-2", "paper-3"], "topic_count": 4}).status_code == 422
            assert client.post("/api/trends/analyze", json={"document_ids": ["paper-1", "paper-2", "paper-3"], "cluster_count": 3}).status_code == 422
            count_db = factory()
            before = count_db.scalar(select(func.count()).select_from(Document))
            count_db.close()
            payload = {"document_ids": ["paper-1", "paper-2", "paper-3"], "topic_count": 3, "top_term_count": 8}
            first_response = client.post("/api/trends/analyze", json=payload)
            assert first_response.status_code == 202
            first_run = client.get(f"/api/trends/runs/{first_response.json()['run_id']}").json()
            assert first_run["status"] in {"completed", "completed_with_warnings"}
            result = first_run["result"]
            listed_run = next(item for item in client.get("/api/trends/runs").json()["items"] if item["run_id"] == first_run["run_id"])
            assert isinstance(listed_run["summary"]["publication_years"], dict)
            assert listed_run["summary"]["publication_years"]["known_paper_count"] == 2
            assert result["topic_count"] == 3 and result["topic_model_status"] == "completed"
            assert all(topic["top_terms"] and topic["label"] == ", ".join(item["term"] for item in topic["top_terms"][:3]) for topic in result["topics"])
            assert result["clustering"]["status"] == "completed" and result["clustering"]["silhouette_score"] is not None
            assert len(result["clusters"]) >= 2 and all(row["cluster_id"] for row in result["documents"])
            assert result["projection"]["status"] == "completed" and result["projection"]["explained_variance_ratio"]
            assert result["publication_years"]["known_paper_count"] == 2
            assert result["publication_years"]["unknown_paper_count"] == 1
            assert result["duration_ms"] > 0 and result["topic_diversity"] is not None
            assert result["evidence_validation"]["all_references_resolve_to_selected_current_chunks"] is True
            assert result["evidence"] and all(item["document_id"] in payload["document_ids"] and item["chunk_id"].startswith("chunk-") for item in result["evidence"])
            assert result["topic_cluster_associations"]
            pairwise = [item["top_term_jaccard"] for index, first in enumerate(result["topics"]) for second in result["topics"][index + 1:] for item in [{"top_term_jaccard": len(set(term["term"] for term in first["top_terms"][:10]) & set(term["term"] for term in second["top_terms"][:10])) / max(1, len(set(term["term"] for term in first["top_terms"][:10]) | set(term["term"] for term in second["top_terms"][:10])))}]]
            assert result["mean_top_term_jaccard_overlap"] == pytest.approx(float(np.mean(pairwise)))
            second_response = client.post("/api/trends/analyze", json=payload)
            second_run_id = second_response.json()["run_id"]
            second = client.get(f"/api/trends/runs/{second_run_id}").json()["result"]
            assert [topic["label"] for topic in result["topics"]] == [topic["label"] for topic in second["topics"]]
            assert [doc["cluster_id"] for doc in result["documents"]] == [doc["cluster_id"] for doc in second["documents"]]
            assert [doc["topic_associations"] for doc in result["documents"]] == [doc["topic_associations"] for doc in second["documents"]]
            update_db = factory()
            nlp = update_db.query(NLPAnalysis).filter_by(document_id="paper-1").one()
            nlp.keywords = [{"term": "changed NLP input"}]
            update_db.commit()
            update_db.close()
            assert client.get(f"/api/trends/runs/{second_run_id}").json()["is_stale"] is True
            count_db = factory()
            assert count_db.scalar(select(func.count()).select_from(Document)) == before
            count_db.close()
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_trend_api_handles_single_document_without_forcing_clusters(tmp_path, monkeypatch):
    engine, factory = _database(tmp_path, _texts()[:1])
    app = _app_with_factory(factory, monkeypatch)
    try:
        with TestClient(app) as client:
            response = client.post("/api/trends/analyze", json={"document_ids": ["paper-1"]})
            result = client.get(f"/api/trends/runs/{response.json()['run_id']}").json()["result"]
            assert result["papers_analyzed"] == 1 and result["topic_count"] == 1
            assert result["clustering"]["status"] == "not_performed"
            assert result["projection"]["status"] == "single_document"
            assert result["publication_years"]["known_paper_count"] == 1
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_trends_api_reports_empty_corpus_and_persists_no_fake_result(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{(tmp_path / 'empty-trends.db').as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    app = _app_with_factory(factory, monkeypatch)
    try:
        with TestClient(app) as client:
            assert client.get("/api/trends/candidates").json()["items"] == []
            response = client.post("/api/trends/analyze", json={})
            assert response.status_code == 409
            assert factory().scalar(select(func.count()).select_from(TrendRun)) == 0
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
