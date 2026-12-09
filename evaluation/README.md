# ContextIQ Stage 8 Evaluation

This directory contains a reproducible, read-only evaluation of the current 10-paper research corpus and the saved Stage 7 analyses. The CV is excluded from the research retrieval benchmark. Evaluation code never writes to the production database.

## Run

From the project root, with the backend virtual environment installed:

```powershell
$env:PYTHONPATH = "backend"
backend\.venv\Scripts\python.exe evaluation\run_retrieval.py
backend\.venv\Scripts\python.exe evaluation\evaluate_nlp.py
backend\.venv\Scripts\python.exe evaluation\evaluate_saved_runs.py
```

For real Qwen inference, first start ContextIQ's backend on `127.0.0.1:8000`, ensure Ollama has the configured `qwen2.5:3b` model, and then run:

```powershell
backend\.venv\Scripts\python.exe evaluation\run_rag_evaluation.py
```

It sends the six pre-registered requests sequentially to the actual Assistant API and saves each completed response immediately. This is CPU intensive and may take several minutes. It records citation IDs and document/page/chunk metadata, but saves only hashes of the returned supporting passage text. After outputs exist, run `backend\.venv\Scripts\python.exe evaluation\build_artifacts.py` to regenerate CSV and SVG charts.

## Method and caveats

- `dataset.json` is a 20-question, provisional agent-annotated benchmark. It contains 17 answerable and 3 unsupported questions. Relevance is currently marked by chunk IDs and selected-document scope; labels are incomplete, have not been independently human reviewed, and must not be interpreted as exhaustive judgments. Do not tune against this dataset and then describe its scores as held-out.
- TF-IDF and MiniLM use the same 571 current research chunks, selected-document constraints, and top five. MiniLM uses stored all-MiniLM-L6-v2 vectors and the same pinned CPU model for query encoding. Ranking medians exclude model startup and query encoding; query-embedding batch time is reported separately. Five warm ranking repetitions were used per question.
- P@5, recall@5, hit rate@5, and reciprocal rank are computed over 17 answerable questions using the provisional known-relevant chunks. Because labels are incomplete, non-retrieved or unjudged chunks cannot be asserted irrelevant; values are exploratory lower-bound-style measurements, not benchmark-grade estimates.
- `rag_questions.json` specifies six real local Qwen calls (four answerable including one cross-paper and two unsupported). Do not treat API HTTP 200 as a grounded-answer success. A validated success requires `grounding_status=citation_links_validated`, valid source IDs/pages, and separate human claim-support review.
- Keyword agreement compares the NLP top 20 terms with available PDF keyword metadata for five papers. Metadata is sparse, inconsistent, and not an exhaustive gold set; these are descriptive exact-normalized matches. No quantitative NER score is reported because there is no independent span/category annotation and stored entities are aggregates without offsets.
- Topic, knowledge, comparison, and research-gap reviews use the exact saved full-corpus Stage 7 runs named in `saved_analysis_review.json`; no analyses were rerun. Evidence-link integrity is checked against SQLite chunk IDs and page ranges. Link integrity does not establish semantic entailment.
- Gap candidates are corpus observations or source-stated limitations/future directions; none proves novelty across the literature. Titles/records flagged as fragments need review before research use.
- SVG figures are generated with Python standard library code. No plotting dependency or model download is added.

## Files

- `dataset.json`, `rag_questions.json`: frozen evaluation inputs.
- `run_retrieval.py`, `run_rag_evaluation.py`, `evaluate_nlp.py`, `evaluate_saved_runs.py`, `build_artifacts.py`: reproducible scripts.
- JSON result files retain ranked chunk identifiers and metadata, real API answer text, and measured durations; source passages are not copied into the retrieval output.
- `metrics.csv`, `retrieval_quality.svg`, `topic_coverage.svg`, and (after real inference) `rag_duration.svg` are derived outputs.
- `STAGE8_EVALUATION_REPORT.md` in this directory interprets the actual results and limitations.

## Stage 8.1 targeted improvement

Stage 8.1 preserves copies of the original Stage 8 inputs, results, report, and configuration in `stage8_1/baseline/`. New outputs are kept under `stage8_1/`; do not overwrite Stage 8 files. The five additional questions in `additional_questions.json` were frozen before final Qwen evaluation (SHA-256 `4d120accdeddb88ede6bc54b5f47b4c7a043aa01acf378cc3793ffbd905128369`); annotations are provisional, not independently human-reviewed.

From the project root, with the backend virtual environment installed:

```powershell
$env:PYTHONPATH = "backend"
backend\.venv\Scripts\python.exe evaluation\stage8_1\run_retrieval_comparison.py
```

This read-only experiment compares TF-IDF, stored-vector MiniLM, and RRF on matched document scopes and judgments. RRF is an experiment only and is not enabled in production. Actual bounded local Qwen requests were recorded separately in `rag_results_after.json`; the extra real-Qwen regression for the unsupported Kubernetes grant-number question is in `rag_r06_guard_check.json`. To repeat those requests, start the local backend and Ollama first; the scripts use the real API and may take several minutes. The R06 repeat verifies the reserved citation-label guard. Do not interpret structural citation mapping as semantic support.

See `STAGE8_1_IMPROVEMENT_REPORT.md` for the root-cause analysis, retrieval metrics, source-support review, verification results, and limitations. HTTP route checks were performed, but no Stage 8.1 browser click-through was available.

## Stage 8.1 files

- `stage8_1/baseline/`: preserved Stage 8 baseline plus frozen additional question set.
- `stage8_1/diagnose_rag_retrieval.py`, `reconstruct_contexts.py`: retrieval/context diagnosis.
- `stage8_1/run_retrieval_comparison.py`, `retrieval_comparison.json`, `retrieval_comparison.csv`: matched retrieval experiment.
- `stage8_1/run_rag_retest.py`, `rag_results_after.json`: six sequential real-model requests and provisional source review.
- `stage8_1/run_r06_guard_check.py`, `rag_r06_guard_check.json`: one additional real-model validation of the citation-label regression fix.
- `stage8_1/build_chart.py`, `stage8_1/stage8_1_metrics.svg`: report-ready graphic from measured retrieval metrics and provisional source review.
- `STAGE8_1_IMPROVEMENT_REPORT.md` in this directory: interpretation and complete results.

## Later integration verification

The final local Stage 11.7 verification snapshot is summarized in [`sanitized_stage11_7_metrics.json`](sanitized_stage11_7_metrics.json). It reports software/browser checks, preservation hashes as aggregate counts, the safe Qwen abstention, and the structured comparison correction. It deliberately contains no document identifiers or per-question answers.
