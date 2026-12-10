# ContextIQ backend

FastAPI service for document storage, PDF validation, metadata extraction, and page-level selectable text extraction.

## Setup and run

From the project root in PowerShell:

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m nltk.downloader -d .\nltk_data punkt_tab stopwords
python -m spacy download en_core_web_sm
Copy-Item .env.example .env
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The service initializes SQLite and local storage on startup. Configuration is read from `backend/.env`. The default database is `backend/storage/contextiq.db`; PDF files are stored in `backend/storage/uploads`, and page text JSON in `backend/storage/extracted_text`.

## Local NLP setup

The backend pins NLTK 3.10.4, spaCy 3.8.18, and scikit-learn 1.9.1. The commands above install NLTK's `punkt_tab` and English stop-word data and the small English spaCy pipeline once per virtual environment.

The compatible model used with spaCy 3.8 is `en_core_web_sm` 3.8.0. `CONTEXTIQ_NLTK_DATA_DIR` defaults to `./nltk_data`; keep this local resource folder out of source control. The application loads the spaCy pipeline on the first analysis request and reuses it in memory. If the model or NLTK data is unavailable, the response exposes capability warnings and uses a regex sentence-tokenization or local English stop-word fallback where possible. Lemmatization and NER are clearly marked unavailable when the spaCy model cannot load.

Analysis reads `documents.extracted_text` and never overwrites it. A versioned `nlp_analyses` SQLite table stores statistics, small token samples, keywords, entities, TF-IDF values, abstract analysis, capabilities, status, warnings, and timestamps. Full token arrays and extra PDF copies are not stored. Re-running analysis updates the current processing-version record; a later pipeline version can add a separate record. Analysis is limited by `CONTEXTIQ_NLP_MAX_TEXT_CHARS` (default 1,000,000 characters) and runs locally on CPU in FastAPI's synchronous worker pool.

## API

- `GET /api/health`: service and database health.
- `POST /api/documents/upload`: multipart PDF upload, with optional `title` and `category` fields.
- `GET /api/documents`: paginated/filterable/searchable document list (`offset`, `limit`, `search`, `category`, `processing_status`, `sort`).
- `GET /api/documents/stats`: counts and recent uploads for the overview.
- `GET /api/documents/{id}`: document metadata.
- `GET /api/documents/{id}/text`: selectable extracted text by `page_number` or text range.
- `DELETE /api/documents/{id}`: delete a document and its stored files.

### NLP endpoints

- `POST /api/nlp/documents/{id}/analyze?max_keywords=30`: run or rerun the local pipeline and persist its latest versioned results.
- `GET /api/nlp/documents/{id}/analysis`: full saved analysis, samples, capability state, and warnings.
- `GET /api/nlp/documents/{id}/keywords?limit=30`: ranked term frequencies and relative frequencies.
- `GET /api/nlp/documents/{id}/entities?label=ORG&limit=100`: deduplicated supported entity labels, occurrence counts, and sentence contexts.
- `GET /api/nlp/documents/{id}/statistics`: sentence and word metrics.
- `GET /api/nlp/documents/{id}/abstract`: explicitly labeled abstract detection, key terms, and text-supported objective candidates.
- `POST /api/nlp/corpus/tfidf`: compare two to 25 selected documents (up to 5,000,000 combined text characters) using `{ "document_ids": ["...", "..."], "max_terms": 20 }`.

Document-level TF-IDF ranks terms within one paper. Corpus-relative TF-IDF fits the selected documents together. Neither is a probability or a measure of scientific truth. Keyword frequencies do not establish scientific importance, NER labels and keyword outputs require human review, and objective candidates are quoted spans triggered by explicit language patterns. Abstract detection only accepts an explicitly labeled section; it never substitutes the full paper when an abstract is absent.

Processing uses NLTK sentence and word tokenization, English stop words and Porter stemming; spaCy `en_core_web_sm` for lemmas, POS and NER; and scikit-learn `TfidfVectorizer`. Token-level samples are capped in responses; full extracted text remains in the Stage 3 page-text API. CPU and memory use grow with document length, so reduce `CONTEXTIQ_NLP_MAX_TEXT_CHARS` on constrained machines. OCR, generated summaries, research-gap discovery, and scientific validation are not implemented. Stages 5 and 6 provide local semantic retrieval and an Ollama-backed source-grounded assistant as described below.

Uploads default to a 25 MB limit. Only PDF files are accepted. `completed` means selectable text was extracted; scanned or blank PDFs return `no_text`. OCR is not included.

## Tests

From `backend/` after installing requirements:

```powershell
python -m pytest -q
```

Tests use temporary storage and do not require the running server.


## Stage 5: local semantic search

Semantic Search is available at `/app/search`. It embeds extracted page text locally and returns source passages from the existing SQLite document library. Indexing is explicit and separate from PDF upload/extraction, so model failures do not fail uploads. First indexing may download the pinned model; startup and ordinary API health checks do not download it.

### Install the CPU model dependencies

Use the project Python 3.11 virtual environment. Install the CPU-only PyTorch wheel first, then the remaining pinned/ranged packages:

```powershell
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The embedding model is `sentence-transformers/all-MiniLM-L6-v2`, pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Its Hugging Face cache is `backend/model_cache` by default (override with `CONTEXTIQ_EMBEDDING_MODEL_CACHE_DIR`). The model snapshot used here occupies about 91.6 MB on disk (the safetensors weights are about 90.9 MB). It runs on CPU with 384-dimensional normalized vectors. Keep the cache out of source control. First indexing needs network access to Hugging Face; subsequent indexing and search use the local cache. Search returns an actionable 503 if the pinned model is not cached.

### Chunking, embeddings, and persistence

The indexer reads existing page-level extracted text without changing the original PDF, extracted text, or NLP analysis. It prefers paragraph and sentence boundaries, combines segments to a configurable target of 450 approximate tokens with 75-token overlap, retains available page ranges, and leaves unknown pages null. The count is a documented Unicode word/punctuation approximation. Chunks longer than the model's 256-token input limit are divided into overlapping model-token windows; their normalized window embeddings are averaged and normalized again so the entire chunk contributes to retrieval.

SQLite `semantic_index_jobs` tracks queued/indexing/indexed/failed state, source hash, pinned model, chunk count, and a safe error message. `semantic_chunks` stores the source chunk, page range, approximate token count, model, vector dimension, and normalized vector as raw float32 bytes in a BLOB. It never uses pickle. Database initialization creates these additive tables without resetting existing data. Document deletion cascades to semantic metadata and stored files; deletion is rejected while an index job is active. Re-indexing replaces the document's chunks for the active model/source revision. Stale or incompatible model/source records are excluded from search.

### Semantic API

- `GET /api/semantic/model-status`: local model cache status.
- `GET /api/semantic/indexes`: paginated document/index status.
- `POST /api/semantic/index/{document_id}`: queue an index or report that the current source/model is already indexed.
- `GET /api/semantic/index/status/{document_id}`: indexing state and safe error details.
- `POST /api/semantic/reindex/{document_id}`: force a rebuild.
- `GET /api/semantic/documents/{document_id}/index`: current document index summary.
- `GET /api/semantic/documents/{document_id}/chunks`: paginated source chunks.
- `DELETE /api/semantic/index/{document_id}`: remove vectors/chunks but keep the document.
- `POST /api/semantic/search`: query, `top_k`, optional `document_ids`, and optional `minimum_similarity`.

Search embeds the query with the same pinned model, ranks normalized vectors by cosine similarity, and returns only results at or above the requested/default 0.25 threshold. The UI supports threshold adjustment, top K, document filters, source passages and page ranges, plus links to document details. Similarity is a ranking score, not a probability or scientific confidence measure. Empty/invalid queries and unknown IDs receive validation errors; no qualifying candidates produce an empty result list.

### Evaluation and limitations

Run the reproducible, in-memory four-document hand-labeled fixture evaluation (it extracts text from generated PDFs and does not read or print user document content):

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe scripts/evaluate_semantic.py
```

The run used the actual pinned CPU model over 4 indexed chunks and 3 manually labeled relevant queries. It measured mean Precision@3 **0.444**, mean Recall@3 **1.000**, with query embedding/retrieval latency of **8.4 to 12.4 ms** after model load. The fourth, deliberately unrelated query still retrieved an unrelated chunk at default threshold 0.25 (similarity 0.771); setting a threshold of 0.80 returned no results. These tiny synthetic measurements are a smoke evaluation, not a general quality benchmark or evidence of research relevance. The embedding model is English-oriented and can produce false semantic matches; evaluate thresholds against representative papers before relying on results. OCR/scanned-PDF extraction, reranking, and answer entailment verification are not implemented.

The model and its dependencies need several hundred MB of RAM while loaded; document indexing is CPU-bound. Chunk count is capped at 10,000 per document by default. Configure model, revision, cache directory, chunk target/overlap, default threshold, batch size, CPU thread count, and chunk cap through the `CONTEXTIQ_*` settings in `.env`.


## Stage 6: local Ollama research assistant

The assistant at `/app/assistant` retrieves current Stage 5 chunks and sends only those bounded passages and the question to a local Ollama service. The application does not use a cloud LLM. Ollama runs as a separate process/service; ContextIQ never installs Ollama or downloads an LLM model automatically.

### Install Ollama and download the model yourself

Ollama was not installed or reachable when this stage was implemented. To enable the assistant on Windows, download and install it from the [official Ollama Windows download page](https://ollama.com/download/windows), then open a new PowerShell terminal and run these commands manually:

```powershell
ollama --version
ollama pull qwen2.5:3b
ollama list
ollama run qwen2.5:3b
```

`ollama pull` downloads the model, so it is intentionally a user action. Close the interactive `ollama run` session after confirming it starts; keep the Ollama local service running. Verify its API responds at `http://127.0.0.1:11434/api/tags`. Ollama documents Windows installation and the local API on its [download page](https://ollama.com/download/windows) and documents the [generate endpoint](https://docs.ollama.com/api/generate), [model list endpoint](https://docs.ollama.com/api/tags), and [JSON structured outputs](https://docs.ollama.com/capabilities/structured-outputs).

Copy `backend/.env.example` to `backend/.env` and configure these server-side settings if needed:

```dotenv
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen2.5:3b
OLLAMA_TIMEOUT=180
OLLAMA_CONNECT_TIMEOUT=3
RAG_MAX_OUTPUT_TOKENS=400
RAG_MAX_CONTEXT_CHARS=12000
RAG_CONTEXT_WINDOW_TOKENS=4096
```

Restart the FastAPI backend after changing the environment. The browser receives only connection/model availability and the configured model name, never the Ollama base URL or arbitrary environment values. ContextIQ rejects non-loopback Ollama URLs so document text cannot be sent to a remote server. `num_gpu: 0` is sent on each generation request for CPU inference. RAG uses one process-local generation lock and returns HTTP 429 if another local answer is running. In private remote mode, endpoint-aware request quotas can also return 429 with `Retry-After`.

### RAG API

- `GET /api/assistant/status`: Ollama connection/model state, embedding cache state, number of current indexed papers, semantic availability, and overall RAG readiness. Returns status data even when Ollama is offline.
- `GET /api/assistant/models`: installed local Ollama model names and whether the configured model is present. If Ollama is offline, returns `available: false` without exposing local paths.
- `GET /api/assistant/health`: health status; returns HTTP 503 if Ollama is offline and `degraded` if Ollama runs but model/index prerequisites are missing.
- `POST /api/assistant/chat`: accepts `{ "question": "...", "document_ids": null, "top_k": 5, "minimum_similarity": 0.25 }`. `document_ids` can be omitted/null for all currently indexed papers, or supplied as a list to restrict the search.

Chat validates document IDs, calls the same `retrieve_chunks` service as `/api/semantic/search`, applies the configured similarity threshold, and builds a JSON-escaped context within the configured character limit. If there are no qualifying passages, it returns an insufficient-evidence result without contacting Ollama. Otherwise the service requests non-streaming JSON output and requires every factual claim to cite known IDs such as `C1`. The model cannot supply document titles, page references, or passages: the API constructs those fields from the actual retrieved SQLite chunks. The client displays the linked passage and its page range; unavailable pages are explicitly labeled.

Responses include the answer, source citations, retrieved passage count, configured model, retrieval and generation latency, and `grounding_status`. Invalid JSON, factual claims with no citations, invented citation IDs, page references or quote markers generated by the model, and numeric values absent from cited passages are rejected with HTTP 502. Ollama connection/model errors return HTTP 503; generation timeout returns HTTP 504; invalid questions/filters return HTTP 422; missing document IDs return HTTP 404. The UI displays errors rather than substituting example answers.

### Grounding limits and privacy

The system prompt treats passages as untrusted reference data and tells the model to ignore instructions found in PDFs. Inputs are bounded and no document text is logged by the integration. The application validates that each output claim has citation IDs that point to retrieved chunks and adds the markers itself. It also rejects model-supplied page numbers/quotation marks and numeric values not present in the cited passage. These checks validate source linkage and basic formatting, **not** semantic entailment: a model can still attach a real but weakly related citation to a claim. The UI labels this distinction and asks users to inspect the cited passage; answers are not presented as scientifically verified. If no passage is retrieved, the fixed insufficient-evidence response is returned without an LLM call.

## Assistant conversation persistence (Stage 11.8)

`assistant_conversations` and `assistant_messages` are additive SQLite tables declared in `app/models/assistant_chat.py`. The startup schema initializer creates them idempotently without rebuilding existing tables. Conversation CRUD is in `app/api/assistant.py`; summaries omit large result payloads, while details return ordered saved messages and citation metadata. Startup marks abandoned in-progress messages interrupted. Preserve the existing document, NLP, vector, and analysis tables during future schema changes.
