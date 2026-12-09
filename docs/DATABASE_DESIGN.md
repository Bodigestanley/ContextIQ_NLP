# Database Design

## Storage overview

The configured default database is `backend/storage/contextiq.db` (SQLite). SQLAlchemy models are declared in `backend/app/models/`. On startup, `Base.metadata.create_all()` creates missing tables; the application does not contain a numbered migration framework. Do not delete/recreate the existing database to install the project.

PDF files are stored under `backend/storage/uploads/`; extracted page payloads are stored under `backend/storage/extracted_text/`. NLP outputs and semantic vectors are persisted in SQLite. There is no external vector-store service.

## Tables and key columns

| Table | Purpose and key data | Relationships |
|---|---|---|
| `documents` | UUID-like string ID, stored/display title, original/stored filename, local file and text paths, byte/page counts, extracted text, optional detected abstract/category, extraction/upload states, PDF metadata JSON, timestamps. | Parent for NLP records and semantic indexing/chunks. |
| `nlp_analyses` | Versioned status and processing version; JSON statistics, token samples, stop words, stemming, lemmatization, keywords, entities, TF-IDF, abstract analysis, capabilities/warnings; timestamps. Unique `(document_id, processing_version)`. | FK `document_id → documents.id`, delete cascade. |
| `semantic_index_jobs` | One status record per document, embedding model, source hash, chunk count, bounded error and run timestamps. | PK/FK `document_id → documents.id`, delete cascade. |
| `semantic_chunks` | Chunk ID, document ID, ordinal, page start/end, source chunk text, approximate token count, source hash, embedding model/dimension, float32 bytes, status/time. Unique `(document_id, embedding_model, chunk_index)`. | FK `document_id → documents.id`, delete cascade. |
| `paper_comparisons` | Comparison ID, selected document ID list as JSON, source fingerprints, queued/running/completed/failed state, result JSON/error, timestamps. | Selected document IDs are JSON; no relational association table. |
| `knowledge_runs` | Run ID, selected document IDs and options/fingerprints as JSON, status, result/evidence/graph JSON, error and times. | IDs are JSON, not per-document FKs. |
| `trend_runs` | Run ID, selected IDs/options/fingerprints, saved topic/cluster/projection result, status/error/times. | IDs are JSON, not per-document FKs. |
| `research_gap_runs` | Run ID, selected IDs/options/fingerprints, candidate/evidence result, status/error/times. | IDs are JSON, not per-document FKs. |
| `assistant_conversations` | Local conversation ID, question-derived or user-edited title, created and last-activity timestamps. | Parent for `assistant_messages`; additively created in Stage 11.8. |
| `assistant_messages` | Message ID, conversation ID, unique optional client message ID, role, content, status, response/citation JSON, effective paper scope, outcome, timestamp. | FK to `assistant_conversations.id`; retry IDs prevent duplicate generation. |
| `schema_migrations` | Idempotent markers for additive SQLite field/table initialization. | Does not rewrite existing document/analysis/index rows. |

## Entity relationship diagram

```mermaid
erDiagram
  DOCUMENTS ||--o{ NLP_ANALYSES : has
  DOCUMENTS ||--o| SEMANTIC_INDEX_JOBS : indexed_by
  DOCUMENTS ||--o{ SEMANTIC_CHUNKS : split_into
  PAPER_COMPARISONS }o..o{ DOCUMENTS : "document_ids JSON, not FK"
  KNOWLEDGE_RUNS }o..o{ DOCUMENTS : "document_ids JSON, not FK"
  TREND_RUNS }o..o{ DOCUMENTS : "document_ids JSON, not FK"
  RESEARCH_GAP_RUNS }o..o{ DOCUMENTS : "document_ids JSON, not FK"
  ASSISTANT_CONVERSATIONS ||--o{ ASSISTANT_MESSAGES : contains
```

Editable full-source version: [10_database_erd.mmd](diagrams/10_database_erd.mmd). The ERD uses dashed/annotated conceptual links for JSON IDs; these are not database-enforced relationships.

## Data lifecycle and integrity

- The upload service writes the original PDF and page-text JSON and inserts the metadata row; duplicate detection compares SHA-256 only among same-size stored candidates.
- NLP analysis reads text and stores a versioned result; current processing version is `nlp-v1`.
- Semantic index jobs capture a hash of the source text and model revision. Current/stale source/model records are filtered before retrieval. Vectors use raw float32 BLOBs rather than pickle.
- Comparison and analysis runs save source fingerprints; APIs can label outputs stale if inputs changed.
- Document deletion removes stored files and related NLP/semantic records through service/ORM behavior. Analysis history is retained unless the document itself is deleted.
- Startup repairs/fails interrupted in-process run states; it does not resume arbitrary interrupted work.
- Startup marks interrupted Assistant user messages as interrupted rather than leaving them permanently generating. Existing research runs are not resubmitted.
- Stage 11.8 creates the Assistant tables additively and idempotently. A verified SQLite online backup was created outside the repository before applying the migration.

## Current verified database counts

Saved Stage 8 / Stage 8.1 readonly checks reported 11 documents, 11 NLP records, 573 semantic chunks, 4 comparison records, 9 knowledge runs, 15 trend runs, and 41 research-gap runs. These are counts at evaluation time, not guaranteed counts after users modify the local workspace.

The Stage 11.8 acceptance snapshot contains 10 documents, 20 NLP records, 10 semantic indexes, 571 semantic chunks, 13 comparisons, 37 knowledge runs, 37 trend runs, 52 research-gap runs, and 0 Assistant conversations after the verification chats were deleted. The acceptance-only analysis run was removed after completion; all 37 pre-existing knowledge runs remain. Earlier Stage 8 counts above reflect a different historical database snapshot.

## Privacy and backups

The database contains extracted document text and research analysis; it is sensitive local project data. Uploaded PDFs and extracted JSON are outside the relational DB and need backup together with SQLite. A Stage 7.6 consistent database backup is recorded in its integration report. Do not commit `.env`, user PDFs, database files, caches, or private backups.
