import numpy as np
import pytest
from pydantic import ValidationError
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database.session import Base, get_db
from app.main import create_app
from app.models.document import Document
from app.models.comparison import PaperComparison
from app.models.nlp_analysis import NLPAnalysis
from app.models.semantic import SemanticChunk, SemanticIndexJob
from app.schemas.comparison import ComparisonCreate
from app.services.comparison import (
    COMPARISON_ALGORITHM_VERSION,
    COMPARISON_FINGERPRINT_SCHEMA,
    ModelComparisonOutput,
    _keywords,
    _similarity_pairs,
    _validate_claims,
    comparison_is_current,
    comparison_scope_fingerprint,
    comparison_source_fingerprint,
    document_readiness,
    is_likely_cv,
    serialize_comparison,
    _normalized_set_similarity,
)
from app.services.semantic.embeddings import model_version
from app.services.semantic.indexing import source_hash


def test_failed_comparison_history_retains_selected_document_ids():
    from datetime import datetime, timezone
    from types import SimpleNamespace

    record = SimpleNamespace(
        id="failed-run",
        document_ids=["paper-a", "paper-b"],
        status="failed",
        created_at=datetime.now(timezone.utc),
        completed_at=None,
        error_message="Local comparison processing failed.",
        result=None,
    )

    serialized = serialize_comparison(record)
    assert serialized["document_ids"] == ["paper-a", "paper-b"]
    assert serialized["status"] == "failed"


class Chunk:
    def __init__(self, vector):
        self.embedding = np.asarray(vector, dtype="<f4").tobytes()
        self.embedding_dimension = len(vector)


class Paper:
    def __init__(self, identifier, title):
        self.id = identifier
        self.title = title


class Analysis:
    def __init__(self, keywords):
        self.keywords = [{"term": word} for word in keywords]


def test_comparison_request_requires_unique_two_to_five_ids():
    with pytest.raises(ValidationError):
        ComparisonCreate(document_ids=["same", "same"])
    with pytest.raises(ValidationError):
        ComparisonCreate(document_ids=["one"])
    assert ComparisonCreate(document_ids=["one", "two"]).document_ids == ["one", "two"]


def test_cv_exclusion_uses_multiple_heading_signals_not_single_words():
    cv = "Professional Summary\nEngineer\nTechnical Skills\nPython\nWork Experience\nProjects\nCertifications"
    academic_paper = "Abstract\nThis paper explores professional summary techniques.\nIntroduction\nMethods\nResults\nConclusion\nReferences"
    assert is_likely_cv(cv)
    assert not is_likely_cv(academic_paper)


def test_claims_require_real_evidence_ids_and_cross_paper_refs_for_comparison():
    evidence = [
        {"evidence_id": "E1", "document_id": "p1", "title": "One"},
        {"evidence_id": "E2", "document_id": "p2", "title": "Two"},
    ]
    good = ModelComparisonOutput.model_validate({"claims": [{"dimension": "methodology", "relation": "similarity", "statement": "Both report controlled experiments.", "claim_kind": "explicit", "evidence_ids": ["E1", "E2"], "paper_assertions": [{"document_id":"p1","statement":"Reports controlled experiments.","assertion_type":"mentioned","evidence_ids":["E1"]},{"document_id":"p2","statement":"Reports controlled experiments.","assertion_type":"mentioned","evidence_ids":["E2"]}]}]})
    assert _validate_claims(good, evidence, {"p1", "p2"})[0]["evidence_ids"] == ["E1", "E2"]
    fabricated = ModelComparisonOutput.model_validate({"claims": [{"dimension": "findings", "relation": "paper_specific", "statement": "A result.", "claim_kind": "explicit", "evidence_ids": ["C99"], "paper_assertions": [{"document_id":"p1","statement":"A result.","assertion_type":"mentioned","evidence_ids":["C99"]}]}]})
    with pytest.raises(ValueError, match="invalid evidence"):
        _validate_claims(fabricated, evidence, {"p1", "p2"})
    unsupported_relation = ModelComparisonOutput.model_validate({"claims": [{"dimension": "findings", "relation": "difference", "statement": "They differ.", "claim_kind": "interpretation", "evidence_ids": ["E1"], "paper_assertions": [{"document_id":"p1","statement":"A finding.","assertion_type":"mentioned","evidence_ids":["E1"]}]}]})
    with pytest.raises(ValueError, match="comparison relation"):
        _validate_claims(unsupported_relation, evidence, {"p1", "p2"})
    with pytest.raises(ValidationError, match="cannot include claims"):
        ModelComparisonOutput.model_validate({"insufficient_evidence": True, "claims": [{"dimension": "findings", "relation": "paper_specific", "statement": "A claim.", "claim_kind": "explicit", "evidence_ids": ["E1"], "paper_assertions": [{"document_id":"p1","statement":"A claim.","assertion_type":"mentioned","evidence_ids":["E1"]}]}]})


def test_glue_claim_requires_a_glue_supporting_passage_from_each_paper():
    evidence = [
        {"evidence_id":"E1","document_id":"transformer","passage":"The Transformer paper reports translation quality and training costs."},
        {"evidence_id":"E2","document_id":"bert","passage":"BERT is evaluated on the GLUE benchmark."},
    ]
    output = ModelComparisonOutput.model_validate({"claims":[{
        "dimension":"evaluation","relation":"similarity","statement":"Both papers use GLUE.","claim_kind":"explicit","evidence_ids":["E1","E2"],
        "paper_assertions":[
            {"document_id":"transformer","statement":"The paper evaluates GLUE.","assertion_type":"evaluated","evidence_ids":["E1"]},
            {"document_id":"bert","statement":"The paper evaluates GLUE.","assertion_type":"evaluated","evidence_ids":["E2"]},
        ],
    }]})
    with pytest.raises(ValueError, match="benchmark term is absent"):
        _validate_claims(output,evidence,{"transformer","bert"})


def test_keywords_and_pairwise_similarity_use_saved_nlp_and_vectors():
    docs = [Paper("p1", "One"), Paper("p2", "Two")]
    shared, unique = _keywords({"p1": Analysis(["retrieval", "method"]), "p2": Analysis(["retrieval", "dataset"])}, docs)
    assert shared == ["retrieval"]
    assert unique == {"p1": ["method"], "p2": ["dataset"]}
    scores = _similarity_pairs(docs, {"p1": [Chunk([1, 0])], "p2": [Chunk([0.8, 0.6])]})
    assert scores[0]["cosine_similarity"] == 0.8


def test_pairwise_tfidf_removes_english_stop_words_from_overlap():
    from types import SimpleNamespace

    docs = [
        SimpleNamespace(id="p1", title="Paper 1", extracted_text="the and of transformer attention mechanism"),
        SimpleNamespace(id="p2", title="Paper 2", extracted_text="the and of blockchain consensus ledger"),
    ]
    scores = _similarity_pairs(
        docs,
        {"p1": [Chunk([1, 0])], "p2": [Chunk([0, 1])]},
    )
    assert scores[0]["tfidf_cosine"] == 0.0
    assert scores[0]["semantic_embedding_cosine"] == 0.0
    assert scores[0]["methods"]["tfidf_cosine"].find("English stop-word removal") >= 0
    assert COMPARISON_ALGORITHM_VERSION == "stage11.7-structured-v2"
    assert "saved chunk embeddings" in scores[0]["method"]


def test_keyword_normalization_and_empty_similarity_sets_are_explicit():
    shared, unique, score = _normalized_set_similarity({
        "p1": {"neural network", "deep learning"},
        "p2": {"neural network", "transformer"},
    })
    assert shared == ["neural network"]
    assert unique == {"p1": ["deep learning"], "p2": ["transformer"]}
    assert score["jaccard"] == pytest.approx(1 / 3, abs=0.0001)
    _, _, empty = _normalized_set_similarity({"p1": set(), "p2": set()})
    assert empty["jaccard"] is None


def test_comparison_freshness_tracks_nlp_metadata_scope_and_semantic_index(tmp_path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'comparison-freshness.db').as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    text = "Abstract\nA neural network method is evaluated.\nIntroduction\nResearch text."
    document = Document(
        id="paper-a", title="Paper A", original_filename="paper.pdf", stored_filename="paper.pdf",
        file_path="uploads/paper.pdf", extracted_text_path="extracted_text/paper.json", file_size=100,
        page_count=2, extracted_text=text, category="AI", metadata_json='{"year":2024}',
        processing_status="completed", upload_status="completed",
    )
    analysis = NLPAnalysis(
        id="nlp-v2-a", document_id=document.id, status="completed", processing_version="nlp-v2",
        keywords=[{"term": "neural network"}], abstract_analysis={"found": True, "text": "A neural network method."},
    )
    digest = source_hash(text)
    index = SemanticIndexJob(document_id=document.id, status="indexed", embedding_model=model_version(), source_hash=digest, chunk_count=4)
    session = factory()
    session.add_all([document, analysis, index])
    session.flush()
    record = PaperComparison(
        id="comparison-v2", document_ids=[document.id],
        source_fingerprints={
            "schema": COMPARISON_FINGERPRINT_SCHEMA,
            "scope_hash": comparison_scope_fingerprint([document.id]),
            document.id: comparison_source_fingerprint(document, analysis, index),
        }, status="completed", result={"claims": [], "evidence": []},
    )
    session.add(record)
    session.commit()
    semantic_revision = dict(record.source_fingerprints[document.id]["semantic_index_revision"])
    assert comparison_is_current(session, record) is True

    analysis.keywords = [{"term": "updated neural network"}]
    session.commit()
    assert comparison_is_current(session, record) is False
    assert record.result == {"claims": [], "evidence": []}
    assert index.source_hash == digest and index.chunk_count == 4
    assert semantic_revision == {
        "status": index.status,
        "embedding_model": index.embedding_model,
        "source_hash": index.source_hash,
        "chunk_count": index.chunk_count,
    }

    record.source_fingerprints[document.id] = comparison_source_fingerprint(document, analysis, index)
    session.commit()
    assert comparison_is_current(session, record) is True
    document.metadata_json = '{"year":2025}'
    session.commit()
    assert comparison_is_current(session, record) is False

    legacy = PaperComparison(
        id="comparison-legacy", document_ids=[document.id],
        source_fingerprints={document.id: digest}, status="completed", result={"claims": ["preserved"]},
    )
    session.add(legacy)
    session.commit()
    assert comparison_is_current(session, legacy) is False
    serialized = serialize_comparison(legacy, is_stale=True)
    assert serialized["is_stale"] is True
    assert "preserved" in serialized["claims"]
    assert "older or changed" in serialized["historical_note"]
    session.close()
    engine.dispose()


def test_readiness_uses_latest_completed_nlp_analysis(tmp_path):
    from datetime import datetime, timezone
    engine = create_engine(f"sqlite:///{(tmp_path / 'comparison-latest-nlp.db').as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, expire_on_commit=False)()
    document = Document(
        id="latest-paper", title="Latest NLP paper", original_filename="paper.pdf", stored_filename="paper.pdf",
        file_path="uploads/paper.pdf", extracted_text_path="extracted_text/paper.json", file_size=10,
        page_count=1, extracted_text="Abstract\nA research paper studies retrieval.\nIntroduction\nMethods\nConclusion",
        processing_status="completed", upload_status="completed", metadata_json="{}",
    )
    older = NLPAnalysis(id="nlp-old", document_id=document.id, status="completed", processing_version="nlp-v1", processed_at=datetime(2025,1,1,tzinfo=timezone.utc))
    latest = NLPAnalysis(id="nlp-latest", document_id=document.id, status="completed_with_warnings", processing_version="nlp-v2", processed_at=datetime(2025,2,1,tzinfo=timezone.utc))
    session.add_all([document, older, latest]); session.commit()
    ready, reason, analysis, index = document_readiness(session, document)
    assert ready and reason is None
    assert analysis.id == "nlp-latest" and analysis.processing_version == "nlp-v2"
    assert index is None
    session.close(); engine.dispose()


def test_candidate_api_marks_cv_ineligible_and_post_rejects_it(tmp_path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'comparison-api.db').as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    cv_text = "Professional Summary\nEngineer\nTechnical Skills\nPython\nWork Experience\nProjects\nCertifications"
    for identifier in ("cv-one", "cv-two"):
        session.add(Document(
            id=identifier, title=identifier, original_filename=f"{identifier}.pdf", stored_filename=f"{identifier}.pdf",
            file_path=f"uploads/{identifier}.pdf", extracted_text_path=f"extracted_text/{identifier}.json", file_size=1,
            page_count=1, extracted_text=cv_text, processing_status="completed", upload_status="completed",
        ))
    session.commit(); session.close()
    app = create_app(initialize_database=False)
    def override_db():
        db = factory()
        try: yield db
        finally: db.close()
    app.dependency_overrides[get_db] = override_db
    try:
        with TestClient(app) as client:
            candidates = client.get("/api/comparisons/candidates").json()["items"]
            assert len(candidates) == 2 and all(not item["eligible"] and "CV" in item["reason"] for item in candidates)
            rejected = client.post("/api/comparisons", json={"document_ids": ["cv-one", "cv-two"]})
            assert rejected.status_code == 409
            assert "CV" in rejected.json()["detail"]
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_active_duplicate_comparison_is_reused_and_cannot_be_deleted(tmp_path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'comparison-duplicate.db').as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    documents = []
    for index in (1, 2):
        text = f"Abstract\nStudy {index} examines network methods.\nIntroduction\nMethods\nConclusion"
        document = Document(
            id=f"duplicate-{index}", title=f"Paper {index}", original_filename=f"paper-{index}.pdf",
            stored_filename=f"paper-{index}.pdf", file_path=f"uploads/paper-{index}.pdf",
            extracted_text_path=f"extracted_text/paper-{index}.json", file_size=10, page_count=1,
            extracted_text=text, processing_status="completed", upload_status="completed", metadata_json="{}",
        )
        analysis = NLPAnalysis(id=f"nlp-duplicate-{index}", document_id=document.id, status="completed", processing_version="nlp-v2")
        session.add_all([document, analysis]); documents.append((document, analysis))
    session.flush()
    from app.services.comparison import comparison_scope_fingerprint
    document_ids = [document.id for document, _ in documents]
    fingerprints = {
        "schema": COMPARISON_FINGERPRINT_SCHEMA,
        "scope_hash": comparison_scope_fingerprint(document_ids, False),
        "configuration": {"include_ai_synthesis": False, "algorithm_version": COMPARISON_ALGORITHM_VERSION},
    }
    for document, analysis in documents:
        fingerprints[document.id] = comparison_source_fingerprint(document, analysis, None)
    session.add(PaperComparison(id="already-queued", document_ids=document_ids, source_fingerprints=fingerprints, status="queued"))
    session.commit(); session.close()
    app = create_app(initialize_database=False)
    def override_db():
        db = factory()
        try: yield db
        finally: db.close()
    app.dependency_overrides[get_db] = override_db
    try:
        with TestClient(app) as client:
            response = client.post("/api/comparisons", json={"document_ids": document_ids, "include_ai_synthesis": False})
            assert response.status_code == 200
            assert response.json()["comparison_id"] == "already-queued"
            assert client.delete("/api/comparisons/already-queued").status_code == 409
            assert len(client.get("/api/comparisons").json()["items"]) == 1
    finally:
        app.dependency_overrides.clear(); engine.dispose()


def test_comparison_job_saves_validated_claims_and_database_sources(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{(tmp_path / 'comparison-run.db').as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    documents = []
    for index, text in enumerate(("Abstract\nWe evaluate a retrieval method in a controlled study.\nMethods\nResults\nConclusion", "Abstract\nWe evaluate a retrieval method on public records.\nMethods\nResults\nConclusion"), start=1):
        identifier = f"paper-{index}"
        doc = Document(id=identifier, title=f"Study {index}", original_filename=f"study-{index}.pdf", stored_filename=f"study-{index}.pdf", file_path=f"uploads/{identifier}.pdf", extracted_text_path=f"extracted_text/{identifier}.json", file_size=12, page_count=2, extracted_text=text, processing_status="completed", upload_status="completed", metadata_json="{}")
        documents.append(doc)
        session.add(doc)
        session.add(NLPAnalysis(id=f"nlp-{index}", document_id=identifier, status="completed", processing_version="test", keywords=[{"term": "retrieval"}, {"term": f"unique{index}"}], abstract_analysis={"found": False}))
        digest = source_hash(text)
        session.add(SemanticIndexJob(document_id=identifier, status="indexed", embedding_model=model_version(), source_hash=digest, chunk_count=1))
        session.add(SemanticChunk(chunk_id=f"chunk-{index}", document_id=identifier, chunk_index=0, page_start=index, page_end=index, chunk_text=f"Study {index} evaluates a retrieval method.", token_count=8, source_hash=digest, embedding_model=model_version(), embedding_dimension=2, embedding=np.asarray([1.0, 0.0], dtype="<f4").tobytes(), embedding_status="indexed"))
    session.add(PaperComparison(id="compare-one", document_ids=[doc.id for doc in documents], source_fingerprints={doc.id: source_hash(doc.extracted_text) for doc in documents}, status="queued"))
    session.commit(); session.close()
    monkeypatch.setattr("app.services.comparison.embed_texts", lambda texts, allow_download: (np.asarray([[1.0, 0.0]] * len(texts), dtype=np.float32), 2))
    monkeypatch.setattr("app.services.comparison.generate", lambda *args, **kwargs: ('{"claims":[{"dimension":"methodology","relation":"similarity","statement":"Both studies evaluate a retrieval method.","claim_kind":"explicit","evidence_ids":["E1","E2"],"paper_assertions":[{"document_id":"paper-1","statement":"Study 1 evaluates a retrieval method.","assertion_type":"evaluated","evidence_ids":["E1"]},{"document_id":"paper-2","statement":"Study 2 evaluates a retrieval method.","assertion_type":"evaluated","evidence_ids":["E2"]}]}],"insufficient_evidence":false}', 1.0))
    from app.services.comparison import run_comparison
    run_comparison("compare-one", factory)
    result_db = factory()
    saved = result_db.get(PaperComparison, "compare-one")
    assert saved.status == "completed"
    assert saved.result["shared_keywords"] == ["retrieval"]
    assert saved.result["ai_synthesis"]["status"] == "completed", saved.result["ai_synthesis"]
    assert saved.result["claims"][0]["evidence_ids"] == ["E1", "E2"]
    assert [(item["document_id"], item["page_start"]) for item in saved.result["evidence"]] == [("paper-1", 1), ("paper-2", 2)]
    assert saved.result["papers"][0]["authors"] == "Not available"
    assert saved.result["generation_time_ms"] == 1.0
    result_db.close(); engine.dispose()


def test_structured_only_comparison_completes_without_index_or_ollama(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{(tmp_path / 'comparison-structured-only.db').as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    for index in (1, 2):
        text = f"Abstract\nStudy {index} considers network security.\nIntroduction\nMethods\nConclusion"
        session.add(Document(
            id=f"structured-{index}", title=f"Study {index}", original_filename=f"study-{index}.pdf",
            stored_filename=f"study-{index}.pdf", file_path=f"uploads/study-{index}.pdf",
            extracted_text_path=f"extracted_text/study-{index}.json", file_size=10, page_count=2,
            extracted_text=text, processing_status="completed", upload_status="completed", metadata_json="{}",
        ))
        session.add(NLPAnalysis(
            id=f"nlp-structured-{index}", document_id=f"structured-{index}", status="completed",
            processing_version="nlp-v2", keywords=[{"term": "network security"}], abstract_analysis={"found": False},
        ))
    session.commit(); session.close()
    app = create_app(initialize_database=False)
    def override_db():
        db = factory()
        try: yield db
        finally: db.close()
    app.dependency_overrides[get_db] = override_db
    monkeypatch.setattr("app.services.comparison.generate", lambda *args, **kwargs: pytest.fail("structured-only must skip Ollama"))
    monkeypatch.setattr("app.api.comparisons.SessionLocal", factory)
    try:
        with TestClient(app) as client:
            response = client.post("/api/comparisons", json={"document_ids": ["structured-1", "structured-2"], "include_ai_synthesis": False})
            assert response.status_code == 200
            result = client.get(f"/api/comparisons/{response.json()['comparison_id']}").json()
            assert result["status"] == "completed"
            assert result["structured_status"] == "completed"
            assert result["ai_synthesis"]["status"] == "not_requested"
            assert result["evidence"] == []
            assert result["insufficient_evidence"] is True
            assert result["ai_synthesis"].get("failure_category") is None
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
