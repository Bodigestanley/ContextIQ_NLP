# ContextIQ ? Final Project Summary

## Project

**Title:** ContextIQ ? AI-Powered Research Paper Analyzer & Knowledge Discovery System  
**Purpose:** A local workspace for storing research PDFs, extracting page-aware text, running NLP and semantic search, and exploring evidence-linked cross-paper analyses.

## Implemented capabilities

- React landing experience with 3D hero scene, animated responsive navigation, and workspace routes.
- FastAPI and SQLite document management, local PDF storage, selectable-text extraction with page references, and deletion.
- NLP analysis with NLTK, optional spaCy model support, and scikit-learn outputs.
- Pinned Sentence Transformers `all-MiniLM-L6-v2` semantic indexing and retrieval.
- Optional Ollama `qwen2.5:3b` assistant, with retrieval-bound evidence checks and abstention states.
- Saved paper comparisons, knowledge/evidence graph runs, topic discovery, research-gap candidates, and read-only dashboard.

These features support exploration; they do not establish scientific truth, claim-level entailment, or novelty. The comparison algorithm was corrected in Stage 11.7 to remove English stopwords from TF-IDF similarity. Historical results remain stored and are marked stale under the revised algorithm. Sample Insights charts are illustrative.

## Verified local corpus snapshot

The active database contains **10 research papers**, **265 research-paper pages**, **20 NLP analysis records** (10 earlier and 10 latest), and **571 semantic chunks**. It has 13 comparison records, 37 saved knowledge runs, 37 trend runs, and 52 gap-analysis runs. The currently active database contains only research papers; historical documentation referred to a CV in an earlier snapshot.

A private pre-release SQLite backup was verified before the current comparison run. Final integrity is `ok`; all 10 baseline PDF hashes, all 10 extracted page-text hashes, all 571 embedding hashes, and all baseline saved-run IDs match. No user PDFs, text, NLP records, or vectors were reset or regenerated.

## Stage 11.7 verification (2026-12-09)

- Backend: **226 passed**. Frontend Node tests: **16 passed**.
- `npm run build`: passed. `npm audit`: **0 vulnerabilities**. `pip check`: no broken requirements.
- Browser: all **13 workspace routes** rendered at desktop 1440px and mobile 390px; overview/comparison also checked at 1920, 1366, 1024, and 768px. No observed console exceptions, post-idle HTTP errors, or horizontal overflow.
- Isolated temporary PDF workflow passed upload, extraction, duplicate and invalid-file handling, NLP, semantic indexing/search, and deletion/storage cleanup. The production corpus was not altered by that test.
- One real Qwen request with bounded retry took **73.48 seconds** and safely abstained for insufficient evidence; it did not produce an accepted generated answer. Browser Assistant did return an extractive answer with a mapped source/page. This is not evidence that Qwen generated a supported answer reliably.
- A structured-only current paper comparison completed with evidence references resolving to database pages. The corrected TF-IDF cosine was **0.0701**, versus the prior stopword-inflated **0.6438**; MiniLM cosine was **0.0664**. These scores measure similarity, not scientific agreement.

The Vite build retains large-chunk warnings: HeroScene 824.93 kB (221.15 kB gzip), BarChart 443.37 kB (128.20 kB gzip). Saved analysis history-list endpoints measured approximately 1.6?2.0 seconds in the local environment. Full details and scope are in [Testing and Evaluation](TESTING_AND_EVALUATION.md) and the sanitized [Stage 11.7 verification metrics](../evaluation/sanitized_stage11_7_metrics.json).

## Stage 11.8 release hotfix snapshot (2026-12-09)

The workspace restores lightweight selections and saved-run identifiers, shares service status across navigation, and persists local Assistant conversations in SQLite. Verification: 230 backend tests and 25 frontend tests passed; production build passed with existing large-chunk warnings; npm audit found zero vulnerabilities and pip check found no broken requirements. Browser verification covered route restoration, an active job across navigation, conversation restore/manage, and stale status during backend outage. It did not demonstrate a Qwen-generated answer. See [Testing and Evaluation](TESTING_AND_EVALUATION.md) and sanitized [Stage 11.8 metrics](../evaluation/sanitized_stage11_8_metrics.json).

Some backend saved-history and dashboard latency targets remain unproven under CPU contention.

## Technology and local operation

Frontend: React 18, React Router DOM 7, Vite 6. Backend: Python 3.11, FastAPI, SQLAlchemy, SQLite, PyMuPDF, NLTK, spaCy, scikit-learn, Sentence Transformers and PyTorch. Optional local inference uses Ollama; no hosted API is configured. Local development is unauthenticated and should stay on loopback. A separate private Tailscale demonstration mode applies an identity allow-list and per-user data partitioning; it has not undergone an independent production security review.

Use [Installation Guide](INSTALLATION_GUIDE.md) and [Demonstration Workflow](DEMO_WORKFLOW.md). `START_CONTEXTIQ.bat` launches/reuses local services; `STOP_CONTEXTIQ.bat` stops launcher-owned processes. `npm run build` followed by `START_CONTEXTIQ.bat -Mode Preview` starts a local preview, not a public production server.

## Academic materials and submission

The `docs/` directory contains the academic report, abstract, methodology, architecture/database/API references, installation and user guides, presentation outline, viva preparation, references and diagrams. Institutional details and approvals remain the student's responsibility. The source-only ZIP excludes the live database, PDFs, extracted text, local model assets, secrets, and per-item evaluation traces. See [package guide](SUBMISSION_PACKAGE_GUIDE.md) and [final checklist](FINAL_SUBMISSION_CHECKLIST.md).
