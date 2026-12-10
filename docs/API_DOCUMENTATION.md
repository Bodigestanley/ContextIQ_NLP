# API Documentation

FastAPI OpenAPI is the executable reference at `http://127.0.0.1:8000/docs` and `/openapi.json` in local mode. Local routes are unauthenticated and use JSON except multipart PDF upload. In private remote mode, middleware checks the exact Tailscale host and authorized identity and scopes records by owner; rate limits vary by endpoint class. Exact response schemas are in `backend/app/schemas/` and endpoint modules in `backend/app/api/`.

## Health and dashboard

| Method and path | Behavior |
|---|---|
| `GET /api/health` | Backend/database health. |
| `GET /api/dashboard/overview` | Read-only current overview; supports bounded `matrix_limit` (2–30, default 20) and `activity_limit` (1–50, default 20). Uses stored compatible runs; does not launch model jobs. |

## Documents

| Method and path | Behavior / parameters |
|---|---|
| `POST /api/documents/upload` | Multipart `file`; optional form `title`, `category`; 201 on stored PDF. 25 MB default cap. |
| `GET /api/documents` | Pagination/filter: `offset` ≥0, `limit` 1–100 (20 default), optional `search`, `category`, `processing_status`, `sort=newest|oldest`. |
| `GET /api/documents/stats` | Actual extraction/NLP counts and recent uploaded records. |
| `GET /api/documents/{document_id}` | Metadata and processing/index summary. |
| `GET /api/documents/{document_id}/text` | Extracted selectable text, page/range selection. |
| `DELETE /api/documents/{document_id}` | Deletes document record and stored file/text; indexing-active conflicts are rejected. |

Common upload responses: 400 unreadable/empty PDF, 409 identical stored PDF, 413 size limit, 415 non-PDF/invalid type. Scanned text is not OCRed.

## NLP

| Method and path | Behavior / parameters |
|---|---|
| `POST /api/nlp/documents/{document_id}/analyze` | Runs synchronous analysis; query `max_keywords` (default 30; validated in endpoint). |
| `GET /api/nlp/documents/{document_id}/analysis` | Current saved version and capability/warning status. |
| `GET /api/nlp/documents/{document_id}/keywords` | Saved ranked term frequencies; `limit` (default 30, bounded). |
| `GET /api/nlp/documents/{document_id}/entities` | Saved entities, optional `label`, bounded `limit`. |
| `GET /api/nlp/documents/{document_id}/statistics` | Saved counts/summary statistics. |
| `GET /api/nlp/documents/{document_id}/abstract` | Explicit-label abstract detection and derived fields; no whole-document fallback. |
| `POST /api/nlp/corpus/tfidf` | Body `{ "document_ids": ["...", "..."], "max_terms": 20 }`; 2–25 documents. |

## Semantic indexing and search

| Method and path | Behavior / parameters |
|---|---|
| `GET /api/semantic/model-status` | Cached embedding model status. |
| `GET /api/semantic/indexes` | Paged index state list. |
| `POST /api/semantic/index/{document_id}` | Queue indexing; 202. Existing current index is returned without rebuild. |
| `POST /api/semantic/reindex/{document_id}` | Queue forced reindex; 202. |
| `GET /api/semantic/index/status/{document_id}` | Job status/error. |
| `GET /api/semantic/documents/{document_id}/index` | Current index summary and `is_current`. |
| `GET /api/semantic/documents/{document_id}/chunks` | Paged page-aware chunks (`offset`, `limit` 1–100). |
| `DELETE /api/semantic/index/{document_id}` | Deletes vector/chunks while retaining source document; 204. |
| `POST /api/semantic/search` | `{ "query": "...", "top_k": 5, "document_ids": null, "minimum_similarity": null }`; query max 1,000 chars, `top_k` 1–50. |

Search scores are cosine similarity for normalized vectors, not probabilities/confidence. Default minimum is 0.25. Missing model cache returns an actionable service error; no new model download is initiated by search.

## Assistant

| Method and path | Behavior |
|---|---|
| `GET /api/assistant/status` | Ollama/model/index readiness. |
| `GET /api/assistant/models` | Local installed model names and configured-model presence. |
| `GET /api/assistant/health` | Assistant health/degraded state. |
| `POST /api/assistant/chat` | `{ "question": "...", "document_ids": null, "top_k": 5, "minimum_similarity": null }`; question 1–2,000 chars, top K 1–20. |

Response fields include `answer`, generated `citations`, separately labeled `evidence_previews` on abstention, retrieved passage count, configured model, retrieval/generation duration, `grounding_status`, and `insufficient_evidence`. Citation metadata is populated by the backend from retrieved chunks. HTTP 503 indicates unavailable Ollama/model/cache; 504 timeout; 502 rejected model output; 429 indicates either a concurrent local generation or a remote rate limit (check `Retry-After` when present); 422 indicates input validation. A citation mapping is not proof of semantic entailment. Frontend request timeout is 240 seconds.

## Paper comparison

| Method and path | Behavior |
|---|---|
| `GET /api/comparisons/candidates` | Eligible papers and reasons/metadata. |
| `POST /api/comparisons` | Body `{ "document_ids": ["...", "..."] }`; 2–5 unique papers. Creates queued record and schedules in-process background task. |
| `GET /api/comparisons` | Recent saved results (up to 50). |
| `GET /api/comparisons/{comparison_id}` | Saved state/result. Poll after creation for completion. |
| `DELETE /api/comparisons/{comparison_id}` | Deletes selected saved comparison record. |

Comparison checks candidate readiness, selected evidence, cosine similarities, keywords, and local model claims. A method or benchmark attributed to a paper must have evidence belonging to that paper; validation includes role/anchor heuristics but is not general entailment verification.

## Knowledge, trends, and research gaps

These run endpoints return a saved run record (typically queued/202), then clients poll the run endpoint. Processing uses FastAPI `BackgroundTasks` inside the current process, not a durable queue.

| Method and path | Body/behavior |
|---|---|
| `GET /api/knowledge/candidates` | Eligible papers and maximum. |
| `POST /api/knowledge/extract` | Optional `document_ids` (≤20), `minimum_document_frequency` 1–20, `maximum_concepts` 10–200 (default 100), `include_llm_findings` false by default. |
| `GET /api/knowledge/runs` | Recent run summaries. |
| `GET /api/knowledge/runs/{run_id}` | Run state, staleness and saved results. |
| `GET /api/knowledge/runs/{run_id}/graph` | Saved graph nodes/edges. |
| `GET /api/trends/candidates` | Eligible papers and limits. |
| `POST /api/trends/analyze` | Optional IDs (≤20); topics 2–12; clusters 2–10; `top_term_count` 5–20. |
| `GET /api/trends/runs` | Recent run summaries. |
| `GET /api/trends/runs/{run_id}` | State, stale flag and result. |
| `GET /api/research-gaps/candidates` | Eligible papers and bounds. |
| `POST /api/research-gaps/analyze` | Optional IDs (≤20); up to six categories; `maximum_candidates` 1–20; `minimum_evidence` 1–5; `include_llm_refinement` must be false (true returns 422). |
| `GET /api/research-gaps/runs` | Recent run summaries. |
| `GET /api/research-gaps/runs/{run_id}` | State, stale flag and candidate evidence. |

All work endpoints validate readiness, selection size, and source fingerprints. Their analyses are corpus-scoped; gap candidates do not establish novelty.

## Error handling and privacy

Request validation returns HTTP 422; missing resources commonly return 404; readiness/conflict states return 409; unexpected exceptions are logged server-side and return a generic 500. Local mode has no authentication. Private remote mode requires the configured host and identity and applies per-user data scoping; HTTP 429 may include `Retry-After`. Avoid sharing document IDs, source content, logs, or local paths in public tickets.

## Assistant conversation endpoints (Stage 11.8)

| Method and path | Behavior |
|---|---|
| `GET /api/assistant/conversations` | Paginated, lightweight conversation summaries; supports search and limit/offset. |
| `POST /api/assistant/conversations` | Creates a local conversation. |
| `GET /api/assistant/conversations/{conversation_id}` | Loads ordered messages. |
| `PATCH /api/assistant/conversations/{conversation_id}` | Renames a conversation. |
| `DELETE /api/assistant/conversations/{conversation_id}` | Deletes the conversation and its messages. |

Conversations are persisted in SQLite. Restoring one displays saved responses and citations without submitting another inference request. Startup marks interrupted in-progress messages as interrupted. `POST /api/assistant/chat` remains compatible and accepts an optional conversation identifier for persistence.
