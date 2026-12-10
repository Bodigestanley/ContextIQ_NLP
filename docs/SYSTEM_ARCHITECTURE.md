# System Architecture

## Scope and implementation boundary

The local development app is a local-first, single-user workflow. The frontend is an SPA; FastAPI exposes JSON/multipart APIs; SQLAlchemy stores application records in SQLite; PDF and extracted-page JSON files are stored locally. NLP, sentence embedding, and LLM inference use local libraries/services. A separate private Tailscale mode serves the same application with identity allow-listing and per-user storage/database scoping. There is no external vector database, cloud backend, or durable distributed job queue.

## Component responsibilities

| Component | Source | Responsibility |
|---|---|---|
| React entry/router | `src/main.jsx`, `src/App.jsx` | Mounts React Router, route-level lazy loading, landing/workspace routing. |
| Shared workspace | `src/components/workspace/WorkspaceLayout.jsx`, `WorkspaceUI.jsx` | Navigation, page shells and shared UI elements. |
| API client | `src/services/documentsApi.js` | Axios base URL/timeouts, per-domain methods, normalized user-facing API errors. |
| FastAPI composition | `backend/app/main.py` | Routers, CORS, startup table initialization, exception handling. |
| Document API/service | `backend/app/api/documents.py`, `backend/app/services/pdf_service.py` | PDF validation, temporary streaming, duplicate hash check, extraction and safe local storage. |
| NLP | `backend/app/services/nlp/` | Text normalization, tokenization/fallback, NLTK/spaCy processing, counts, terms, entities, TF-IDF, abstract detection. |
| Semantic index | `backend/app/services/semantic/` | Page-aware chunking, pinned Sentence Transformers model, float32 vectors, freshness/index state and cosine search. |
| Assistant | `backend/app/api/assistant.py`, `backend/app/services/rag.py`, `ollama.py` | Retrieval/context, local generation, JSON parse, source-ID and simple numeric/quote/page checks. |
| Comparison | `backend/app/services/comparison.py` | Paper readiness, similarity, term overlap, selected evidence, Ollama comparison, per-paper assertion validation. |
| Knowledge | `backend/app/services/knowledge.py` | Candidate concepts/entities/findings, graph edges and evidence references; optional findings enrichment only where configured/requested and available. |
| Trends | `backend/app/services/trends.py` | TF-IDF/NMF, semantic K-Means, PCA, weak year cues, saved-run fingerprinting. |
| Research gaps | `backend/app/services/research_gaps.py` | Section-aware limitation/future-work extraction, cross-paper grouping, evidence context and weighted candidate ranking. |
| Dashboard | `backend/app/api/dashboard.py`, `src/pages/workspace/OverviewPage.jsx` | Read-only overview of stored counts and compatible saved runs. |
| Local services | SQLite + filesystem + local model caches + Ollama | Durable local data and inference dependencies. |

## Architecture diagram

See [01_system_architecture.mmd](diagrams/01_system_architecture.mmd). It distinguishes the HTTP frontend/backend interaction, local storage, embedding-model cache, and separate Ollama service. It does not imply a cloud service or external vector database.

## Data flows

### Document ingestion

The upload route validates extension/MIME, streams to a temporary file with a configured size limit, opens the PDF using PyMuPDF, extracts page text and metadata, computes duplicate file hashes for same-size stored candidates, atomically moves the source PDF to the local uploads folder, writes extracted page JSON, then commits the `documents` record. Scanned or blank PDFs can be retained with a `no_text` state; there is no OCR. See [03_pdf_ingestion.mmd](diagrams/03_pdf_ingestion.mmd).

### NLP processing

The NLP endpoint reads `Document.extracted_text`, applies Unicode normalization, tokenizes sentences/words, removes stop words, uses spaCy when available, and stores the computed record in `nlp_analyses`. The original PDF and extracted text are not overwritten. See [02_nlp_pipeline.mmd](diagrams/02_nlp_pipeline.mmd).

### Semantic indexing and retrieval

Indexing reads the page JSON, segments on paragraph/sentence boundaries, constructs approximate 450-token chunks with 75-token overlap, produces local normalized vectors, and stores vector bytes with source/model hashes and page ranges. Search embeds the query, checks current model/source freshness, scores normalized vectors by dot product (cosine), filters by similarity, applies deterministic ordering, and returns source passages. Stage 8.1 adds per-selected-paper coverage only for multi-paper Assistant calls. See [04_semantic_pipeline.mmd](diagrams/04_semantic_pipeline.mmd).

### Generation and saved analysis jobs

Assistant chat generation is synchronous with a process-local lock and calls Ollama at a loopback URL. Stage 11.8 adds SQLite-backed local conversation/message persistence; browser preferences remain lightweight local state. Comparison and research-intelligence analyses are created as records and run using FastAPI background tasks; clients retrieve saved state/results through run endpoints. BackgroundTasks run inside the API process, so they are not a separate durable queue. See [05_rag_sequence.mmd](diagrams/05_rag_sequence.mmd), [06_comparison.mmd](diagrams/06_comparison.mmd), [07_knowledge.mmd](diagrams/07_knowledge.mmd), [08_trends.mmd](diagrams/08_trends.mmd), and [09_research_gaps.mmd](diagrams/09_research_gaps.mmd).

## Interface and security boundaries

In local mode, the frontend uses the local API at `http://127.0.0.1:8000` and Vite normally listens at `http://127.0.0.1:5173`; this mode is unauthenticated and should stay on loopback. Private remote mode serves the frontend and API through the preconfigured Tailscale identity proxy, checks an exact host and allow-listed identity, and scopes data by owner in a separate database/storage tree. The Ollama adapter remains loopback-only; document text is not sent to a hosted model API. The private mode has not received an independent production security review.

## Diagram source and export

Twelve Mermaid source files are under `diagrams/`. Mermaid CLI (`mmdc`) was not installed in this environment, so no SVG exports of architecture diagrams are claimed. The existing Stage 8 and Stage 8.1 evaluation SVG charts were copied from their saved artifacts into `figures/` without altering their data.
