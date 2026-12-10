# ContextIQ Local Smoke Test Checklist

Use this checklist without deleting any existing research document. The verified test upload used an isolated temporary database; repeat upload/index tests only with an isolated database or a clearly disposable PDF.

## Start services

- [ ] Run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\check_environment.ps1`; resolve required failures and review optional-resource warnings.
- [ ] Double-click `START_CONTEXTIQ.bat`; confirm the launcher identifies existing ContextIQ services or starts them on loopback. Do not approve takeover of an unknown listener.
- [ ] Verify `http://127.0.0.1:8000/api/health` and open the displayed frontend URL. Stop only launcher-owned services with `STOP_CONTEXTIQ.bat`.
- [ ] Python 3.11 virtual environment is present at `backend/.venv` (verified here: Python 3.11.9).
- [ ] Node.js and npm are installed (verified here: Node 24.14.0, npm 11.9.0).
- [ ] If backend dependencies are missing, from `backend/` run `py -3.11 -m venv .venv`, then `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.
- [ ] If frontend dependencies are missing, from the project root run `npm.cmd install`.
- [ ] Use `backend/.env.example` as the configuration reference. Create `backend/.env` from it only if needed; never overwrite an existing local `.env` or commit secrets.
- [ ] Ollama is running locally and `qwen2.5:3b` is installed.
- [ ] If Ollama or the model is missing, start the local service (`ollama serve` where required), then install the configured model with `ollama pull qwen2.5:3b`.
- [ ] `all-MiniLM-L6-v2` is cached locally at the pinned revision in `backend/.env.example`.
- [ ] From `backend/`, run `.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000`.
- [ ] From the project root, run `npm.cmd run dev -- --host 127.0.0.1 --port 5173`.
- [ ] Confirm `http://127.0.0.1:8000/api/health` is healthy and open `http://127.0.0.1:5173/`.

## Navigation and layout

- [ ] On `/`, confirm the hero text, 3D scene or its fallback, section links, and “Launch workspace” button.
- [ ] Enter `/app`; confirm the live overview shows 11 uploaded documents, 10 eligible research papers, 265 research pages, and 571 research-paper chunks.
- [ ] Visit each sidebar route: `/app/documents`, `/app/nlp`, `/app/search`, `/app/assistant`, `/app/compare`, `/app/knowledge`, `/app/trends`, `/app/research-gaps`, `/app/insights`, `/app/settings`.
- [ ] Refresh `/app` directly; it should remain on Overview. An unknown route should return to `/`.
- [ ] At a narrow/mobile viewport, open the navigation drawer and check that the page itself does not scroll horizontally; wide tables/charts should scroll inside their panels.
- [ ] Check browser console for uncaught errors and failed API requests.
- [ ] If capturing screenshots, use real non-private demo data and record route, date, viewport, and whether the data/model response is live; never fabricate outputs or expose the CV.

## Research workflows

- [ ] Documents: inspect paper titles, extraction status, and a selected page of extracted text. Confirm the CV is excluded from research-only comparison/analytics.
- [ ] NLP: select BERT and view its saved keywords, entities, TF-IDF, and abstract metadata; missing PDF metadata should remain visibly missing.
- [ ] Semantic Search: query `How does the BERT model architecture process context?`; inspect the result passage, page reference (top hit was pages 3–4), similarity label, and “Open source document” link.
- [ ] Assistant: verify Ollama/model/retrieval status. Ask a short question supported by retrieved passages. Review every returned source page. If it abstains, show the insufficiency state; do not present it as a successful answer. The Stage 7.6 BERT request abstained after retrieving five passages.
- [ ] Compare: open the existing completed three-paper comparison. Confirm its saved status and inspect evidence and similarity values; do not start a new model run solely for the demo.
- [ ] Knowledge: open current full-corpus saved run `9bee0130-48c1-4223-9ae0-c6865aa6287d`; inspect concept evidence and graph links.
- [ ] Trends: open current full-corpus run `88729a58-3734-40b5-962b-137a0dc226ff`; show five topics, four clusters, and any warnings as stored.
- [ ] Research gaps: open current full-corpus run `4b7a5764-63e6-4b5b-b1bb-a9ab56fbb262`; show candidate evidence and the notice that candidates are not proof of novelty.
- [ ] Insights: confirm sample charts remain labeled illustrative and are not attributed to uploaded papers.

## Optional isolated upload test

- [ ] Use a separate temporary SQLite database and storage directory.
- [ ] Upload a one-page selectable-text PDF and confirm document detail shows extracted text and page count.
- [ ] Run NLP and confirm a completed or completed-with-warnings status.
- [ ] Index the document and confirm `indexed` plus a positive chunk count.
- [ ] Delete only the isolated test document and verify its record and stored files are removed.
- [ ] Close the isolated server and remove its temporary database/storage folder.

## Security and project state

- [ ] For local mode, keep the backend bound to `127.0.0.1`; local mode has no authentication.
- [ ] Do not expose `.env`, SQLite, uploaded PDFs, model cache, or backup files.
- [ ] This checklist covers local mode, which is unauthenticated; do not expose the local server to a LAN or public network.
- [ ] Use `START_CONTEXTIQ.bat -Mode Preview` only after `npm.cmd run build`; preview uses loopback port 4173 and is not a public production host.
- [ ] The source package excludes private databases, PDFs, extracted text, models, per-item evaluation artifacts, and logs.
