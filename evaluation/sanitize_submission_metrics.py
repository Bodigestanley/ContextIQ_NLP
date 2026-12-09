"""Create a submission-safe aggregate-only metrics file; never copy item-level prompts/results."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
stage8 = json.loads((ROOT / "consolidated_metrics.json").read_text(encoding="utf-8"))
stage81 = json.loads((ROOT / "stage8_1" / "retrieval_comparison.json").read_text(encoding="utf-8"))


def diagnostic_block(value: dict) -> dict:
    return {
        "question_count": value["question_count"],
        "answerable_count": value["answerable_count"],
        "metrics": value["metrics"],
    }


sanitized = {
    "notice": "Aggregate-only export. Item-level questions, answers, document IDs, chunk IDs, and retrieval traces are intentionally omitted.",
    "stage8": {
        "retrieval": stage8["retrieval"],
        "nlp_keywords": stage8["nlp_keywords"],
        "nlp_ner": stage8["nlp_ner"],
        "saved_topics": stage8["saved_topics"],
        "knowledge": stage8["knowledge"],
        "research_gaps": stage8["research_gaps"],
        "real_qwen": {key: value for key, value in stage8["real_qwen"].items() if key != "per_request"},
        "warm_api_performance": stage8["warm_api_performance"],
    },
    "stage8_1": {
        "annotation_status": stage81["annotation_status"],
        "candidate_paper_count": stage81["candidate_paper_count"],
        "chunk_count": stage81["chunk_count"],
        "embedding_model": stage81["embedding_model"],
        "tfidf_configuration": stage81["tfidf_configuration"],
        "rrf": stage81["rrf"],
        "query_embedding_median_ms": stage81["query_embedding_median_ms"],
        "stage8_diagnostic": diagnostic_block(stage81["stage8_diagnostic"]),
        "stage8_rag_diagnostic": diagnostic_block(stage81["stage8_rag_diagnostic"]),
        "additional_frozen": diagnostic_block(stage81["additional_frozen"]),
        "combined": diagnostic_block(stage81["combined"]),
    },
}

target = ROOT / "sanitized_aggregate_metrics.json"
target.write_text(json.dumps(sanitized, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Wrote aggregate-only metrics: {target.name}")
