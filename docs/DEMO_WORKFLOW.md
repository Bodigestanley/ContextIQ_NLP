# ContextIQ demonstration workflow

This walkthrough demonstrates the current local application with the existing corpus. It does not assert that analytical outputs are academically validated. Use copies of documents when testing destructive actions.

## 1. Start services

Recommended one-click launch: double-click `START_CONTEXTIQ.bat`. It checks Python/Node setup and local model availability, verifies the backend/frontend on loopback, reuses recognized healthy ContextIQ services, and opens the browser. It never downloads a model. If a port is occupied by an unrecognized service, it stops and leaves that process alone. To stop launcher-owned services, double-click `STOP_CONTEXTIQ.bat`.

For a built local preview, run `npm.cmd run build` once and start `START_CONTEXTIQ.bat -Mode Preview`; the preview URL uses port 4173. Vite Preview is only a local demo server.

Manual development startup remains available in two PowerShell terminals from the project root.

Backend terminal:

```powershell
Set-Location backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Frontend terminal:

```powershell
npm run dev -- --host 127.0.0.1
```

Open the Vite URL printed in the frontend terminal (normally `http://127.0.0.1:5173`). The API health and interactive documentation are at `http://127.0.0.1:8000/api/health` and `http://127.0.0.1:8000/docs`.

## 2. Suggested demonstration sequence

1. Show the landing page and navigate to the research workspace.
2. Open **Documents** and show document inventory and page-aware extracted text. Do not show private document contents in a public recording.
3. Open **NLP Analysis** and select a processed research paper. Explain that tokenization, keyword, entity, abstract, and TF-IDF outputs depend on extraction and optional local NLP assets.
4. Open **Semantic Search**, select indexed papers, submit a focused question, then inspect the returned passage, document, and page. Similarity is a ranking score, not confidence or proof.
5. Open **Compare Papers** and show a saved comparison. Treat generated findings as candidates and inspect their evidence references.
6. Show **Knowledge Discovery**, **Research Trends**, and **Research Gaps** using saved runs. Explain corpus scope and that gap candidates do not establish novelty. Current saved results are scoped to the selected corpus and may take a few seconds to load.
7. Open **Research Assistant** and check local model status before asking a question. Recent local conversations persist in SQLite and can be searched, renamed, restored, or deleted. Restoring a conversation displays saved output without rerunning inference. Qwen CPU generation may take a while; Stage 11.8 browser persistence testing restored an extractive fallback, not a Qwen-generated answer. Report abstention or validation errors faithfully. During an outage, status may show last-known state until refreshed.
8. Show the dashboard and identify sample/illustrative charts as such where labeled.

## 3. Safe demo practices

- Local development mode has no authentication. Keep local services bound to loopback and do not expose them to a network. Private remote mode is a separate, allow-listed Tailscale setup.
- Do not upload a confidential document to a shared or recorded environment.
- Do not delete existing corpus records during the demo. If demonstrating deletion, use a clearly identified temporary copy and verify the chosen record before deletion.
- Wait for indexing/analysis jobs to complete before navigating away, then refresh the saved run list if needed.
- Local Ollama must already be running with the configured model for Assistant generation. Status checks do not prove a response is correct.
- Stage 11.7 browser screenshots were captured outside the source tree during local verification. They are not included in the source package because they depict the local corpus.

## 4. Known demonstration limitations

The Assistant does not yet demonstrate reliable supported Qwen answers. Evaluation annotations are provisional and small. CPU inference is slow. The exact evidence and limitations are documented in [Testing and Evaluation](TESTING_AND_EVALUATION.md), [Limitations and Future Scope](LIMITATIONS_AND_FUTURE_SCOPE.md), and [Stage 8.1 report](../evaluation/STAGE8_1_IMPROVEMENT_REPORT.md).
