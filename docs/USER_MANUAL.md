# ContextIQ User Manual

## Before opening the application

Start the backend at `127.0.0.1:8000`, the Vite frontend at `127.0.0.1:5173`, and Ollama only if you intend to use local LLM generation. Confirm `/api/health`. For vector search, check the local embedding model status. The workspace does not require Ollama for document upload or basic NLP, but local inference does require the configured `qwen2.5:3b` model.

## Open the workspace

Open `http://127.0.0.1:5173/`. The landing page links to the workspace. Use the sidebar or open `/app`. The workspace pages are Overview, Documents, NLP Analysis, Semantic Search, Assistant, Compare Papers, Knowledge, Trends, Research Gaps, Research Insights, and Settings.

## Upload and inspect a PDF

1. Open **Documents**.
2. Choose a `.pdf`; optional title/category can be supplied. Default upload cap is 25 MB.
3. Wait for extraction state. A `no_text` status can mean the document is scanned or has no selectable text; OCR is not included.
4. Open the document detail and select page text. Page numbers come from PDF page order.
5. In local mode, do not expose the unauthenticated server beyond your machine. The private Tailscale demonstration is a separate mode; use only the authorized demonstration workspace for that mode.

## Run NLP analysis

1. Select a document and open **NLP Analysis**.
2. Start analysis. The backend processes normalized extracted text and stores a versioned analysis.
3. Review statistics, token samples, stop-word effects, stems/lemmas, keywords, entities, TF-IDF and abstract detection.
4. Read any capability warnings. If NLTK data or spaCy model is missing, fallbacks/disabled features are reported.
5. Treat entities and keyword ranks as machine-generated leads, not validated scientific annotations. A missing abstract is not replaced by full-text summary.

## Build a semantic index and search

1. From the Documents page, request semantic indexing. Indexing is explicit and separate from upload.
2. Wait for the job state to become `indexed`; first use may load/download the pinned model.
3. Open **Semantic Search**, enter a focused question or phrase, select document filters/top K/threshold if useful, then submit.
4. Open each passage’s source document and verify the page. Similarity score ranks results; it is not confidence or evidence entailment.
5. Reindex only when source text/model freshness requires it. Deleting an index keeps the original document.

## Use the Research Assistant

1. Open **Assistant** and review Ollama/model/retrieval readiness. Use **New chat** to start a separate saved conversation.
2. Select the paper(s) the question should use. A short, direct question is easier to review.
3. Wait for local inference; CPU requests can take tens of seconds and may take longer.
4. Review every generated claim against the actual cited passage and page. `citation_links_validated` means citation IDs/pages were structurally linked, not that semantic entailment was proved.
5. On an insufficient-evidence result, inspect any separately labeled extractive previews as source evidence only; they are not generated answers. On HTTP errors, read the user-safe message and retry later rather than treating an error as an answer.
6. Historical Stage 8.1 diagnostic: two supported answers among four provisionally answerable prompts, with one incomplete response and one response containing an unsupported extra claim. It is not a reliability guarantee. A later unsupported grant question was blocked by the citation-label guard; it returned an error rather than a graceful abstention.
7. Recent chats are stored locally in SQLite. Search the title list, select a saved chat to restore its messages and citations without another model call, or use the pencil/trash controls to rename/delete. Deletion asks for confirmation. Conversation context is not included in later prompts; each question is independent.

## Compare papers

1. Open **Compare Papers** and select 2–5 eligible research papers.
2. Request comparison. The API saves a queued run and processes it using an in-process background task.
3. Refresh/poll saved comparison status until complete or failed.
4. Inspect pairwise similarity, shared/unique terms, paper-specific claims and evidence passages. Missing metadata remains missing.
5. A valid evidence link may still fail to support a generated claim. The historical cross-paper GLUE claim is flagged as unsupported and remains preserved.

## Explore knowledge, topics, and gaps

- **Knowledge:** create/select a saved knowledge run; inspect concept/entity evidence and graph. Shared terms indicate selected-paper overlap, not agreement or causation.
- **Trends:** run topic/clustering analysis after papers are ready. NMF labels and K-Means clusters are descriptive. Publication year may be unknown or only a weak source cue.
- **Research Gaps:** run deterministic discovery; read the source passages, candidate category, score breakdown and evidence count. These are selected-corpus follow-up leads, not proof of novelty. Optional LLM refinement is disabled.
- **Overview:** read actual document/NLP/index counts and compatible saved-run summaries.
- **Insights:** sample charts are illustrative and must not be interpreted as uploaded-paper results.
- **Settings:** inspect local service status; this is not a cloud account/preferences page.

## New versus saved results

Uploads/NLP/index jobs update document-specific persisted state. Comparison, knowledge, trend and gap analyses create saved runs with status and source fingerprints. A completed run may be marked stale if underlying documents/analyses/indexes change. Opening an existing run reads its saved result; it does not imply that analysis has been rerun. Workspace selections, filters and saved-run IDs are restored from small local browser preferences; PDF text, embeddings, and graphs are not copied into browser storage.

## Deleting data

Delete only a document you intend to remove. The backend removes associated stored PDF/extracted page JSON and related analysis/index rows. Do not delete files directly from the storage folder while the API is running. For a practice test, use an isolated temporary database and storage directory.
