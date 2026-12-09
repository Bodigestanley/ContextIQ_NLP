# Installation and Developer Guide (Windows PowerShell)

This guide matches the checked-in scripts and environment examples. Use a local copy and keep user PDFs/database files private. Verified development tools in the current environment were Python 3.11.9, Node.js 24.14.0, and npm 11.9.0; these are observations, not universal minimum versions.

## One-time Windows setup and one-click launch

This repository targets Python 3.11 and Node.js 20.19 or newer (verified here: Node 24.14.0). From the project root, run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\\scripts\\setup_contextiq.ps1
```

The script reuses `backend/.venv`, uses `backend/requirements.txt` and `package-lock.json`, installs only when required dependencies are missing, seeds example `.env` files only if missing, and creates storage directories without replacing a database. It does not install NLP data or download MiniLM/Qwen weights. Existing configuration is preserved. Use `-VerifyOnly` to check without installing.

Then double-click `START_CONTEXTIQ.bat` or run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\\scripts\\start_contextiq.ps1`. The launcher binds to `127.0.0.1`, reuses recognized healthy services, refuses unrecognized port listeners, and records only processes it starts. `STOP_CONTEXTIQ.bat` checks recorded PID, executable path, and process start-time before stopping a launcher-owned process. Services running before launch are left alone. Ownership records and logs are stored under `%LOCALAPPDATA%\\ContextIQ`, outside the project archive.

Run diagnostics at any time:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\\scripts\\check_environment.ps1
```

The checker reports interpreter/dependency status, NLP/model assets, local Ollama/Qwen availability, read-only SQLite access, storage directories, ports, and disk space. It does not print environment values or document contents, and it does not download models.

## 1. Install frontend dependencies

From the project root:

```powershell
npm.cmd install
```

The checked-in `package-lock.json` defines resolved npm dependencies. To point the Vite app to a non-default local API, set `VITE_API_BASE_URL` in a root `.env` file; default is `http://127.0.0.1:8000`.

## 2. Create the backend environment

```powershell
Set-Location backend
py -3.11 -m venv .venv
```

Install CPU PyTorch first, then the requirements as described in [Backend Developer Guide](BACKEND_DEVELOPER_GUIDE.md):

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install NLTK data and spaCy English model:

```powershell
.\.venv\Scripts\python.exe -m nltk.downloader -d .\nltk_data punkt_tab stopwords
.\.venv\Scripts\python.exe -m spacy download en_core_web_sm
```

The backend README records compatibility with spaCy 3.8.18 and `en_core_web_sm` 3.8.0. If optional NLP data is absent, some functions use documented fallbacks and report warnings. Do not assume lemmatization/NER remains available without its model.

Create configuration only when no local file exists (do not overwrite existing developer secrets/settings):

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Return to project root for frontend environment or startup:

```powershell
Set-Location ..
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

The frontend root `.env.example` sets only `VITE_API_BASE_URL`. Backend settings are in `backend/.env.example`.

## 3. Start FastAPI

From the `backend/` directory:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The default SQLite database is `backend/storage/contextiq.db`. Original PDFs and page JSON are in `backend/storage/uploads` and `backend/storage/extracted_text`. `create_all()` initializes missing tables; retain and back up the complete existing storage folder.

Verify `http://127.0.0.1:8000/api/health`. Interactive OpenAPI UI: `http://127.0.0.1:8000/docs`; machine-readable schema: `http://127.0.0.1:8000/openapi.json`.

## 4. Start the frontend

In a second terminal from the repository root:

```powershell
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173/`. The workspace routes start at `/app`.

### Local production-build preview

Build with `npm.cmd run build`, then start `START_CONTEXTIQ.bat -Mode Preview`. The preview binds to loopback on port **4173**, distinct from development port **5173**. Vite embeds `VITE_API_BASE_URL` at build time; Preview requires the API base configured for `127.0.0.1:8000`. Vite Preview is for local review/demo, not a hardened public production host. Direct workspace URL and refresh behavior should be checked with the manual browser checklist on the target browser.

## 5. Optional local semantic model

Semantic indexing uses `sentence-transformers/all-MiniLM-L6-v2` pinned in `backend/.env.example` to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. First indexing requires model assets to be cached/downloaded; app API health does not download the model. `GET /api/semantic/model-status` reports local availability. Runtime code uses CPU and normalized 384-dimensional embeddings.

## 6. Optional Ollama and local assistant

Install Ollama separately from [Ollama for Windows](https://ollama.com/download/windows), start its loopback service, then manually obtain the configured model:

```powershell
ollama --version
ollama pull qwen2.5:3b
ollama list
```

Backend defaults: `OLLAMA_BASE_URL=http://127.0.0.1:11434`, `OLLAMA_MODEL=qwen2.5:3b`, `OLLAMA_TIMEOUT=180`, and `OLLAMA_CONNECT_TIMEOUT=3`. Keep Ollama bound to loopback. It is optional for document/NLP/search use but required for local generation and model-backed comparison/enrichment paths. No model is silently pulled by ContextIQ.

## 7. Verify, test, and evaluate

```powershell
# project root
npm.cmd run build
npm.cmd audit

# backend directory
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
```

The Stage 8 scripts and frozen data are documented in `evaluation/README.md`. Stage 8.1’s retrieval comparison is reproducible without model generation. The real Qwen scripts require a running local server/model and may take several minutes; use those only when a live inference evaluation is intended.

## 8. Configuration and troubleshooting

Main settings include database/storage directories, 25 MB default upload cap, one-million-character NLP cap, NLTK data directory, embedding model/revision/cache, chunk target 450/overlap 75, minimum similarity 0.25, CPU thread/batch limits, RAG context limits, and knowledge/trend/gap run bounds. See `backend/.env.example` for the complete list. Restart FastAPI after changing `backend/.env`.

- **Frontend cannot reach API:** check `VITE_API_BASE_URL`, backend process/port, and configured CORS origins.
- **PDF reports no text:** it may contain scanned pages; OCR is not implemented.
- **NLP capability warning:** install the local NLTK data and spaCy model; inspect saved warning/capability fields.
- **Semantic index unavailable:** verify model cache/revision and document extracted text; index explicitly from Documents.
- **Assistant unavailable/slow:** verify Ollama `/api/tags`, configured model, loopback URL and timeouts. CPU generation may be slow or abstain; inspect actual citations and saved Stage 8.1 evaluation rather than promising an answer.
- **Unexpected status:** inspect local FastAPI logs and `/docs`; do not expose database paths or private source text publicly.

## Version-control hygiene

Exclude `.env`, `.venv`, `node_modules`, `backend/storage`, uploaded PDFs, extracted private text, model caches and backups. No authentication is implemented. Do not expose this service to the public internet.

## SQLite backup and recovery

Create a consistent SQLite backup while the application may be running:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\\scripts\\backup_contextiq.ps1
```

By default the timestamped copy is stored under `%LOCALAPPDATA%\\ContextIQ\\backups`. The script resolves the active SQLite path from backend settings, uses Python's SQLite online backup API with a read-only source, and verifies `PRAGMA integrity_check` and the table set. It reports path, timestamp, size, and SHA-256, not document content. A database copy does not include referenced PDFs or extracted page JSON; back up `storage/uploads` and `storage/extracted_text` with it using a private file backup process.

For recovery, stop ContextIQ and preserve copies of the current database and file storage. Validate the selected backup in an isolated temporary copy with SQLite read-only and `PRAGMA integrity_check` before restoring. To restore the live system, stop the backend, replace the configured DB with the verified backup, restore the matching upload/extracted-text directories from the same backup set, restart, and check `/api/health` plus `/api/documents/stats`. Never test recovery by overwriting the active database.

## Sanitized source archive

Run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\\scripts\\package_submission.ps1`. It writes an explicit-allowlist ZIP under ignored `submission/` and inspects it for databases, PDFs, `.env`, caches, dependencies, and logs. Only aggregate metric tables and charts are included; item-level evaluation prompts, answers, retrieval traces, and source-derived excerpts are excluded. It is a source package, not a private data backup. See [Source Package Guide](SUBMISSION_PACKAGE_GUIDE.md) and [Package Contents](SUBMISSION_PACKAGE_CONTENTS.md).
