# Final submission checklist

## Included and verified in source package

- [x] Regenerated `submission/ContextIQ_Source_Submission_*.zip` with `scripts/package_submission.ps1` after the Stage 11.7 verification and documentation updates.
- [x] Inspected the ZIP entry listing and SHA-256; confirmed no real `.env`, SQLite/database files, backups, PDFs, extracted text, model files, or logs are present.
- [x] Submission ZIP is source-only and separate from the private working database and research corpus.
- [x] Package includes the academic Markdown report, architecture/database/API/methodology documents, setup/run scripts, source code, dependency lockfiles, sanitized aggregate metrics, and diagrams.
- [ ] Use the corpus manifest to obtain paper copies through the lawful publisher/repository or institutional route; verify the locally supplied `BAGAA_M_35_ED.pdf` source metadata and redistribution rights.

## Personal and institutional completion

- [ ] Replace student, registration, institution, department, programme, supervisor, session, date, signature, declaration, certificate, and acknowledgement placeholders with truthful approved material.
- [ ] Obtain required supervisor and institutional authorization. No signature or certificate is supplied by this repository.
- [ ] Export and proofread DOCX/PDF from `docs/PROJECT_REPORT.md`; render Mermaid diagrams before final export.
- [ ] Create the presentation deck from `docs/PRESENTATION_OUTLINE.md` using institutional styling, if required.
- [x] Capture genuine local browser screenshots for Stage 11.7 route verification; the corpus-specific images remain outside the source package. Capture separate non-private demo screenshots if the institution requires them.
- [ ] If including any PDFs in a separate submission, verify the license permits redistribution. The provided source ZIP intentionally contains none.
- [ ] Review all claims and historical metrics with the project supervisor; evaluation labels are provisional and not independently human-reviewed.
- [x] Stage 11.7 verified all 13 workspace routes at desktop and mobile sizes, direct route loading, console, idle network requests, and horizontal overflow. Repeat on the target presentation machine if its environment differs.
- [ ] Create a fresh private SQLite backup and back up its associated `uploads` and `extracted_text` directories before the live demonstration.

## Demonstration readiness

- [x] The documented startup environment validation passed; it used defaults because no local `.env` file was present.
- [x] Started with `START_CONTEXTIQ.bat`; backend 8000 and frontend 5173 responded on loopback.
- [x] Verified installed Qwen model. Real Qwen check safely abstained; do not promise a successful generated answer.
- [ ] Use only loopback addresses. No authentication is implemented, so do not share through a public or LAN endpoint.
- [ ] Keep a copy of the source-only ZIP and private data backup separate.

