# ContextIQ source submission package

This is an explicitly curated source-code archive for academic review. It is not a data backup or a ready-to-run binary bundle.

## Included

Frontend and backend source, backend tests, dependency manifests, `package-lock.json`, environment examples, setup/start/stop/backup scripts, user/developer/academic documentation, Mermaid sources, aggregate evaluation metrics, sanitized Stage 11.7 and Stage 11.8 verification summaries, and report charts.

## Deliberately excluded

The production SQLite database, original CV and research PDFs, extracted page text, `backend/storage`, database backups, real `.env` files, logs, `node_modules`, Python virtual environments/caches, NLTK/spaCy/Sentence Transformer model assets, Ollama model storage, item-level evaluation question/answer/retrieval JSON, and the corpus folder. These may contain private, source-derived, copyrighted, or machine-specific material.

The aggregate metrics and charts are not sufficient to reproduce an item-level evaluation by themselves. The evaluation scripts require appropriate benchmark inputs and a locally indexed corpus. See `docs/RESEARCH_CORPUS_MANIFEST.md` for source routes; acquire and use papers only under their applicable access terms.

## Setup and execution

Extract the archive, open PowerShell in its root, and follow `INSTALLATION_GUIDE.md`. Run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_contextiq.ps1` when installation is required. The script does not download large models automatically. Start with `START_CONTEXTIQ.bat`; stop with `STOP_CONTEXTIQ.bat`.

The default local mode in this package has no authentication. Keep it bound to `127.0.0.1`; do not expose it publicly. A private Tailscale mode exists separately and is not configured by the submission package.
