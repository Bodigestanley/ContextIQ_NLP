"""Run the small labeled semantic-retrieval evaluation on in-memory extracted PDFs."""

from __future__ import annotations

import time
from uuid import uuid4

import numpy as np
import pymupdf

from app.core.config import settings
from app.models.semantic import SemanticChunk
from app.services.semantic.chunking import chunk_pages
from app.services.semantic.embeddings import embed_texts, model_version
from app.services.semantic.retrieval import rank_chunks


CORPUS = [
    {
        "title": "Fault-tolerant distributed services",
        "text": "Distributed services preserve availability with redundant replicas. Consensus protocols detect node failure and elect a replacement leader so service can continue.",
        "relevant_queries": {"exact terminology", "paraphrased reliability", "conceptual failure recovery"},
    },
    {
        "title": "Service recovery after outages",
        "text": "After an outage, recovery systems replay transaction logs and move workload to healthy nodes to restore service operation.",
        "relevant_queries": {"conceptual failure recovery"},
    },
    {
        "title": "Garden irrigation planning",
        "text": "Garden irrigation planning considers soil moisture, sunlight exposure, crop rotation, and seasonal rainfall.",
        "relevant_queries": set(),
    },
    {
        "title": "Quantum measurement methods",
        "text": "Quantum measurement experiments study entanglement, photon polarization, and superconducting circuits.",
        "relevant_queries": set(),
    },
]

QUERIES = [
    ("exact terminology", "redundant replicas preserve availability"),
    ("paraphrased reliability", "how do distributed services keep running when a machine fails"),
    ("conceptual failure recovery", "restore service after an outage using logs and healthy machines"),
    ("no relevant content", "quantum entanglement in superconducting circuits"),
]


def extract_pdf(text: str) -> list[dict]:
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), text)
    data = pdf.tobytes()
    pdf.close()
    with pymupdf.open(stream=data, filetype="pdf") as source:
        return [{"page_number": index + 1, "text": page.get_text("text")} for index, page in enumerate(source)]


def main() -> None:
    all_chunks = []
    for document in CORPUS:
        for chunk in chunk_pages(extract_pdf(document["text"])):
            all_chunks.append({**chunk, "document_title": document["title"], "relevant_queries": document["relevant_queries"]})

    chunk_vectors, dimension = embed_texts([chunk["chunk_text"] for chunk in all_chunks], allow_download=False)
    db_chunks = []
    for index, (chunk, vector) in enumerate(zip(all_chunks, chunk_vectors, strict=True)):
        db_chunks.append((SemanticChunk(
            chunk_id=str(uuid4()),
            document_id=str(index),
            chunk_index=chunk["chunk_index"],
            page_start=chunk["page_start"],
            page_end=chunk["page_end"],
            chunk_text=chunk["chunk_text"],
            token_count=chunk["token_count"],
            source_hash="evaluation-only",
            embedding_model=model_version(),
            embedding_dimension=dimension,
            embedding=vector.astype("<f4", copy=False).tobytes(),
            embedding_status="indexed",
        ), chunk["document_title"], chunk["relevant_queries"]))

    print(f"Model: {model_version()} (CPU, {dimension} dimensions)")
    print(f"Indexed chunks: {len(db_chunks)}")
    precisions = []
    recalls = []
    for label, query in QUERIES:
        started = time.perf_counter()
        query_vectors, _ = embed_texts([query], allow_download=False)
        ranked = rank_chunks(
            query_vectors[0],
            [(chunk, title) for chunk, title, _ in db_chunks],
            top_k=3,
            minimum_similarity=settings.semantic_min_similarity,
        )
        latency = (time.perf_counter() - started) * 1000
        expected = {doc["title"] for doc in CORPUS if label in doc["relevant_queries"]}
        returned_titles = [title for _, _, title in ranked]
        relevant_count = sum(title in expected for title in returned_titles)
        print(f"{label}: {latency:.1f} ms; results={len(ranked)}; sources={[(title, chunk.page_start, round(score, 3)) for score, chunk, title in ranked]}")
        if expected:
            precisions.append(relevant_count / 3)
            recalls.append(relevant_count / len(expected))

    if precisions:
        print(f"Mean Precision@3 (3 labeled queries): {sum(precisions) / len(precisions):.3f}")
        print(f"Mean Recall@3 (3 labeled queries): {sum(recalls) / len(recalls):.3f}")
    print("These measurements describe only this small, manually labeled PDF fixture corpus.")


if __name__ == "__main__":
    main()
