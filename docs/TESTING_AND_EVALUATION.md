# Testing and Evaluation

## Stage 11.7 final verification (2026-12-09)

| Check | Result |
|---|---|
| Backend test suite | 226 passed |
| Frontend tests (`npm run test:frontend`) | 16 passed |
| Frontend production build | Passed; large HeroScene and BarChart chunks still warn |
| `npm audit --audit-level=low` | 0 vulnerabilities |
| Python `pip check` | No broken requirements |
| SQLite integrity | `ok` |
| Browser routes | 13/13 workspace routes; desktop 1440px and mobile 390px |

Overview and Compare also rendered at 1920, 1366, 1024 and 768px. No browser console exceptions, post-idle HTTP errors, or horizontal overflow were observed in the checked route set. Screenshots were captured outside the source tree to avoid packaging user/corpus content.

A temporary one-page PDF was tested against isolated temporary storage: upload, text/page extraction, duplicate rejection, invalid/corrupt input handling, NLP analysis, semantic indexing and search, deletion, and associated file cleanup passed. The production database and uploaded PDFs were not used for this workflow.

## Data preservation

The final production database integrity check passed. Compared with the protected pre-release backup, all 10 original document records and PDF/page-text hashes match, all 571 semantic embedding hashes match, all 20 NLP records remain, and every baseline comparison/knowledge/trend/gap run ID remains. The final database contains 12 comparison records, one more than the baseline, from the intentional Stage 11.7 structured-only validation. No reindex or database reset occurred.

## Assistant reliability

One real request was sent through the Assistant API to installed `qwen2.5:3b`, including its bounded retry. It completed in 73.48 seconds and returned a safe insufficient-evidence abstention; no generated answer or citation was accepted. A separate browser request returned an extractive fallback with a source and page resolved from the database. That demonstrates the fallback path, not reliable Qwen answer generation. CPU latency and safe abstentions remain limitations.

The stored Stage 11.3 evaluation has an accounting discrepancy: its follow-up declares 12 questions but contains 11 result records, and nine model inference calls are recorded. The base phase has eight records/eight calls. Six exact prompts overlap between phases, so phase totals are not combined into one accuracy denominator. The follow-up outcomes include four source-reviewed verbatim extracts, one partially unsupported generated response, one evidence-only fallback, two appropriate abstentions, and three retrieval-miss abstentions; no fully supported generated answer was demonstrated in that follow-up. These manually reviewed, small diagnostic cases are not benchmark estimates.

## Comparison validation and algorithm correction

A test exposed TF-IDF similarity inflation from shared stopwords. The comparison now uses English stopword removal and reports algorithm `stage11.7-structured-v2`. In the tested pair, TF-IDF cosine moved from 0.6438 to 0.0701; semantic cosine was 0.0664 and keyword Jaccard was 0.0. One current structured-only comparison completed, and all seven evidence references resolved to source documents and database pages. Eleven historical comparisons remain preserved and stale under the revised algorithm; two older failed records also remain preserved. Similarity is not a measure of agreement or truth.

## Performance and bundle

The production build's main JS is 386.11 kB minified (128.05 kB gzip); the 3D HeroScene chunk is 824.93 kB (221.15 kB gzip), and BarChart is 443.37 kB (128.20 kB gzip). Vite's large-chunk warning remains. Measured saved-history list requests took about 1.6?2.0 seconds locally; saved-run details were under 104 ms. These are local observations, not service-level guarantees.

## Prior scientific evaluation

The Stage 8 and Stage 8.1 evaluation reports remain available in `../evaluation/`. Their small provisional relevance labels do not constitute independent human ground truth. Stage 8.1 RRF remained experimental and was not adopted. Structural citation resolution confirms that a source exists; it does not establish that the source entails a generated claim.

The sanitized aggregate [Stage 11.7 metrics](../evaluation/sanitized_stage11_7_metrics.json) are included in the source submission. Raw per-question model responses, corpus-derived excerpts and document identifiers are excluded.

## Stage 11.8 release hotfix verification (2026-12-09)

The hotfix adds bounded frontend GET caching, workspace selection/run restoration, shared stale-aware service status, and SQLite-backed local Assistant conversations. See the sanitized aggregate [Stage 11.8 metrics](../evaluation/sanitized_stage11_8_metrics.json); it contains no document titles, IDs, prompts, answers, passages, or local paths.

- Backend tests: **230 passed**. Frontend tests: **25 passed**. Production build passed with existing large hero/chart chunk warnings. `npm audit --audit-level=moderate`: **0 vulnerabilities**. `pip check`: no broken requirements.
- Real-browser warm navigation: 30 transitions across Knowledge, Trends, and Gaps; median 128 ms, mean 152 ms, and 28/30 at or below 200 ms. Eleven GET requests served candidate/history/detail and shared status across the repeated loop. No observed JavaScript exceptions or failed requests. These are warm repeated-navigation timings, not first-load results.
- Assistant saved messages restored in browser after backend restart without another inference request. The saved answer used the extractive fallback with a database-resolved citation/page, not Qwen generation. During backend outage, stale status was shown rather than falsely claiming confirmed offline/model-missing state.
- A Knowledge job remained tracked while navigating away and restored its completed result without resubmission. The temporary acceptance run and chats were removed after verification; no test conversations remain in SQLite.
- Database integrity was `ok`; preserved counts/hashes: 10 documents/PDFs/page-text records, 20 NLP records, 571 semantic chunks/embedding hashes, 13 comparisons, 37 knowledge runs, 37 trend runs, 52 gap runs.

### Performance interpretation

Repeated browser navigation met the 200 ms threshold in 28/30 transitions. Backend samples are less conclusive: saved-history medians were 651 ms (Knowledge), 574 ms (Trends), and 522 ms (Gaps); dashboard median was 3.66 seconds. Twenty already-open browser contexts were polling status during that sample, so it was CPU-contended and not directly comparable to the earlier baseline; the dashboard target was not demonstrated. First feature visits were 597–870 ms. The extractive Assistant request had a 15.86-second cold retrieval/embedding initialization; generation was 0 seconds because no LLM call was needed. These measurements do not demonstrate reliable Qwen performance.
