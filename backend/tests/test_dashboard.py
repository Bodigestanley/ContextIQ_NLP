import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from app.database.session import Base, get_db
from app.main import create_app
from app.models.comparison import PaperComparison
from app.models.document import Document, utc_now
from app.models.knowledge import KnowledgeRun
from app.models.nlp_analysis import NLPAnalysis
from app.models.research_gap import ResearchGapRun
from app.models.semantic import SemanticChunk, SemanticIndexJob
from app.models.trends import TrendRun
from app.services.dashboard import _compatible_run, _similarity_matrix, build_dashboard_overview
from app.services.semantic.embeddings import model_version
from app.services.semantic.indexing import source_hash


def _fixture(tmp_path, *, include_runs=True, invalid_second_vector=False):
    engine = create_engine(f"sqlite:///{(tmp_path / 'dashboard.db').as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    now = utc_now()
    vectors = ([1.0, 0.0, 0.0], [0.8, 0.6, 0.0])
    for index, (identifier, title, category) in enumerate((("p1", "Paper one", "Systems"), ("p2", "Paper two", "Security"))):
        text = f"Abstract\nAttention networks improve systems research. Page {index + 1}."
        digest = source_hash(text)
        document = Document(id=identifier, title=title, original_filename=f"{identifier}.pdf", stored_filename=f"{identifier}.pdf", file_path=f"uploads/{identifier}.pdf", extracted_text_path=f"text/{identifier}.json", file_size=100, page_count=index + 2, extracted_text=text, category=category, processing_status="completed", upload_status="completed", metadata_json="{}", created_at=now)
        analysis = NLPAnalysis(id=f"nlp-{identifier}", document_id=identifier, status="completed", processing_version="test", keywords=[{"term": "attention networks", "frequency": 3}], entities=[{"name": "Network", "label": "ORG"}], created_at=now, updated_at=now, processed_at=now)
        index_job = SemanticIndexJob(document_id=identifier, status="indexed", embedding_model=model_version(), source_hash=digest, chunk_count=1, created_at=now, completed_at=now, updated_at=now)
        vector = np.asarray(vectors[index], dtype=np.float32)
        db = factory()
        db.add_all([document, analysis, index_job])
        embedding = b"bad" if invalid_second_vector and index == 1 else vector.astype("<f4").tobytes()
        db.add(SemanticChunk(chunk_id=f"chunk-{identifier}", document_id=identifier, chunk_index=0, page_start=1, page_end=1, chunk_text=text, token_count=20, source_hash=digest, embedding_model=model_version(), embedding_dimension=3, embedding=embedding, embedding_status="indexed", created_at=now))
        db.commit(); db.close()
    db = factory()
    cv = Document(id="cv1", title="CV", original_filename="cv.pdf", stored_filename="cv.pdf", file_path="uploads/cv.pdf", extracted_text_path="text/cv.json", file_size=50, page_count=1, extracted_text="Professional Summary\nTechnical Skills\nWork Experience\nCertifications", processing_status="completed", upload_status="completed", metadata_json="{}", created_at=now)
    db.add(cv)
    if include_runs:
        doc_ids = ["p1", "p2"]
        concept_evidence = {"evidence_id": "K1", "document_id": "p1", "document_title": "Paper one", "chunk_id": "chunk-p1", "page_start": 1, "page_end": 1, "excerpt": "Attention networks improve systems research."}
        knowledge_result = {"papers_analyzed": 2, "concept_count": 1, "shared_concept_count": 1, "unique_concept_count": 0, "entity_count": 2, "entities_returned": 1, "entities_truncated": True, "entities": [{"name": "Network", "label": "ORG"}], "concepts": [{"normalized_name": "attention networks", "document_frequency": 2, "total_occurrences": 6, "relevance_score": 0.8, "document_ids": doc_ids, "evidence_ids": ["K1"]}], "evidence": [concept_evidence], "graph": {"nodes": [{"id": "concept:attention networks", "label": "attention networks", "node_type": "concept", "document_frequency": 2}], "edges": [{"source": "concept:attention networks", "target": "corpus:selected", "relationship_type": "shared_across_papers", "weight": 2}], "node_count": 3, "edge_count": 1, "nodes_truncated": False, "edges_truncated": False}}
        trend_result = {"papers_analyzed": 2, "topic_count": 1, "topics": [{"topic_id": "topic-1", "label": "attention, networks", "document_prevalence": 2, "prevalence_percent": 100, "top_terms": [{"term": "attention", "weight": 0.5}], "associated_papers": [{"document_id": "p1", "title": "Paper one", "association_score": 0.8}, {"document_id": "p2", "title": "Paper two", "association_score": 0.7}]}], "cluster_count": 1, "clusters": [{"cluster_id": "cluster-1", "label": "systems", "size": 2, "representative_document_ids": ["p1", "p2"]}], "documents": [{"document_id": "p1", "x": 0.1, "y": 0.2, "cluster_id": "cluster-1", "publication_year": {"year": 2020, "confidence": "source_cue"}}, {"document_id": "p2", "x": 0.3, "y": 0.4, "cluster_id": "cluster-1", "publication_year": {"year": None, "confidence": None}}], "projection": {"status": "completed", "distance_note": "Projection note."}, "publication_years": {"known_paper_count": 1, "distribution": [{"year": 2020, "paper_count": 1, "document_ids": ["p1"]}], "year_trend_note": "Selected corpus only."}, "similarity_pairs": []}
        gap_result = {"candidate_count": 1, "category_distribution": {"methodological_gap": 1}, "duration_ms": 42, "candidates": [{"candidate_id": "g1", "title": "Candidate", "category": "methodological_gap", "priority_score": 62, "evidence_ids": ["G1"], "related_papers": [{"document_id": "p1", "title": "Paper one"}]}], "evidence": [{"evidence_id": "G1", "document_id": "p1", "paper_title": "Paper one", "chunk_id": "chunk-p1", "page_start": 1, "page_end": 1, "excerpt": "A source limitation passage."}]}
        db.add_all([
            KnowledgeRun(id="k-full", document_ids=doc_ids, source_fingerprints={}, options={}, status="completed", result=knowledge_result, created_at=now, completed_at=now),
            KnowledgeRun(id="k-subset", document_ids=["p1"], source_fingerprints={}, options={}, status="completed", result={"concept_count": 99}, created_at=now, completed_at=now),
            TrendRun(id="t-full", document_ids=doc_ids, source_fingerprints={}, options={}, status="completed", result=trend_result, created_at=now, completed_at=now),
            ResearchGapRun(id="g-full", document_ids=doc_ids, source_fingerprints={}, options={}, status="completed", result=gap_result, created_at=now, completed_at=now),
            PaperComparison(id="c-done", document_ids=doc_ids, source_fingerprints={"p1": source_hash("Abstract\nAttention networks improve systems research. Page 1."), "p2": source_hash("Abstract\nAttention networks improve systems research. Page 2.")}, status="completed", result={"generation_time_ms": 1000, "pairwise_similarity": [{"document_a_id": "p1", "document_b_id": "p2", "cosine_similarity": 0.9}]}, created_at=now, completed_at=now),
            PaperComparison(id="c-failed", document_ids=doc_ids, source_fingerprints={}, status="failed", created_at=now, completed_at=now),
        ])
    db.commit(); db.close()
    return engine, factory


def _client(factory):
    app = create_app(initialize_database=False)
    def override_db():
        db = factory()
        try:
            yield db
        finally:
            db.close()
    app.dependency_overrides[get_db] = override_db
    return TestClient(app)


def test_dashboard_api_uses_saved_corpus_and_excludes_cv_from_research_counts(tmp_path, monkeypatch):
    _, factory = _fixture(tmp_path)
    monkeypatch.setattr("app.services.dashboard.knowledge_fresh", lambda db, run: True)
    monkeypatch.setattr("app.services.dashboard.trends_fresh", lambda db, run: True)
    monkeypatch.setattr("app.services.dashboard.gaps_fresh", lambda db, run: True)
    with _client(factory) as client:
        response = client.get("/api/dashboard/overview")
        assert response.status_code == 200
        result = response.json()
    stats = result["corpus"]["statistics"]
    assert stats["total_uploaded_documents"] == 3
    assert stats["eligible_research_papers"] == 2
    assert stats["completed_nlp_research_papers"] == 2
    assert stats["latest_completed_nlp_analysis_documents"] == 2
    assert stats["indexed_research_papers"] == 2
    assert stats["research_page_total"] == 5
    assert stats["research_semantic_chunk_total"] == 2
    assert stats["completed_comparison_runs"] == 1
    assert result["analyses"]["knowledge"]["run"]["run_id"] == "k-full"
    assert result["analyses"]["knowledge"]["concept_count"] == 1
    assert result["analyses"]["trends"]["publication_years"]["source_cue_count"] == 1
    assert result["analyses"]["research_gaps"]["candidate_count"] == 1
    assert result["analyses"]["research_gaps"]["candidates"][0]["evidence"][0]["page_start"] == 1
    comparison = next(item for item in result["analyses"]["comparisons"]["recent"] if item["run_id"] == "c-done")
    assert comparison["is_stale"] is True
    assert comparison["similarities"] == []


def test_compatible_saved_run_selection_skips_newer_subset_and_stale_runs(tmp_path):
    _, factory = _fixture(tmp_path)
    with factory() as db:
        docs = ["p1", "p2"]
        selected = _compatible_run(db, KnowledgeRun, lambda session, run: True, docs)
        assert selected.id == "k-full"
        selected = _compatible_run(db, KnowledgeRun, lambda session, run: run.id != "k-full", docs)
        assert selected is None


def test_compatible_run_reuses_freshness_for_identical_corpus_fingerprints(tmp_path):
    _, factory = _fixture(tmp_path)
    with factory() as db:
        db.add(KnowledgeRun(
            id="k-newer-same-inputs",
            document_ids=["p1", "p2"],
            source_fingerprints={},
            options={},
            status="completed",
            result={},
            created_at=utc_now(),
            completed_at=utc_now(),
        ))
        db.commit()
        checks = []

        def fresh_check(session, run):
            checks.append(run.id)
            return True

        selected = _compatible_run(db, KnowledgeRun, fresh_check, ["p1", "p2"])
        assert selected is not None
        assert checks == [selected.id]


def test_empty_database_and_missing_or_failed_runs_are_explicit(tmp_path):
    _, factory = _fixture(tmp_path, include_runs=False)
    with factory() as db:
        result = build_dashboard_overview(db)
    assert result["corpus"]["statistics"]["eligible_research_papers"] == 2
    assert result["analyses"]["knowledge"]["available"] is False
    assert result["analyses"]["trends"]["available"] is False
    assert result["analyses"]["research_gaps"]["available"] is False

    engine = create_engine(f"sqlite:///{(tmp_path / 'empty.db').as_posix()}")
    Base.metadata.create_all(engine)
    empty_factory = sessionmaker(bind=engine, expire_on_commit=False)
    with empty_factory() as db:
        empty = build_dashboard_overview(db)
    assert empty["corpus"]["statistics"]["total_uploaded_documents"] == 0
    assert empty["analyses"]["similarity_matrix"]["status"] == "empty"


def test_similarity_matrix_uses_current_saved_vectors_and_handles_invalid_vectors(tmp_path):
    _, factory = _fixture(tmp_path, invalid_second_vector=True)
    with factory() as db:
        docs = db.scalars(select(Document).where(Document.id.in_(["p1", "p2"]))).all()
        indexes = {identifier: db.get(SemanticIndexJob, identifier) for identifier in ("p1", "p2")}
        matrix = _similarity_matrix(db, docs, indexes, 30)
    assert matrix["available_papers"] == 1
    assert matrix["values"][0][0] == 1.0
    assert matrix["values"][0][1] is None
    assert matrix["vector_warnings"] == 1


def test_dashboard_limits_are_validated_and_read_is_non_mutating(tmp_path, monkeypatch):
    _, factory = _fixture(tmp_path)
    monkeypatch.setattr("app.services.dashboard.knowledge_fresh", lambda db, run: True)
    monkeypatch.setattr("app.services.dashboard.trends_fresh", lambda db, run: True)
    monkeypatch.setattr("app.services.dashboard.gaps_fresh", lambda db, run: True)
    with factory() as db:
        before = {model.__name__: db.scalar(select(func.count()).select_from(model)) for model in (Document, NLPAnalysis, SemanticChunk, KnowledgeRun, TrendRun, ResearchGapRun)}
    with _client(factory) as client:
        assert client.get("/api/dashboard/overview?matrix_limit=31").status_code == 422
        assert client.get("/api/dashboard/overview?activity_limit=51").status_code == 422
        assert client.get("/api/dashboard/overview?matrix_limit=2&activity_limit=1").status_code == 200
    with factory() as db:
        after = {model.__name__: db.scalar(select(func.count()).select_from(model)) for model in (Document, NLPAnalysis, SemanticChunk, KnowledgeRun, TrendRun, ResearchGapRun)}
    assert before == after


def test_recent_activity_is_newest_first_and_result_lists_are_bounded(tmp_path, monkeypatch):
    _, factory = _fixture(tmp_path)
    monkeypatch.setattr("app.services.dashboard.knowledge_fresh", lambda db, run: True)
    monkeypatch.setattr("app.services.dashboard.trends_fresh", lambda db, run: True)
    monkeypatch.setattr("app.services.dashboard.gaps_fresh", lambda db, run: True)
    with factory() as db:
        result = build_dashboard_overview(db, matrix_limit=2, activity_limit=3)
    assert len(result["activity"]) <= 3
    dates = [item["occurred_at"] for item in result["activity"]]
    assert dates == sorted(dates, reverse=True)
    assert len(result["analyses"]["similarity_matrix"]["papers"]) == 2
