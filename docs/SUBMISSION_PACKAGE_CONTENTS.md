# Sanitized evaluation artifacts in the source package

The package includes aggregate scores, counts, timing summaries, charts, and sanitized Stage 11.7 and Stage 11.8 verification summaries at `evaluation/sanitized_stage11_7_metrics.json` and `evaluation/sanitized_stage11_8_metrics.json`. Stage 8 and Stage 8.1 scientific evaluation reports are included; the evaluation directories are not copied wholesale.

Item-level question text, answer text, document/chunk IDs, ranked results, retrieval traces, and source-derived excerpts are omitted because those records combine locally indexed paper metadata and user-supplied evaluation material. The Stage 8 sanitized JSON is built from an explicit field allowlist with `sanitize_submission_metrics.py`; the Stage 11.7 summary contains only aggregate verification counts and timings, with no document IDs, titles, prompts, answer text, passages, or machine-specific paths. the included CSV files contain aggregate metric names and numeric values only. Existing report charts were inspected; the topic-term chart is excluded because it contains corpus-derived labels.

The source archive does **not** contain a complete rerunnable evaluation dataset. Reproduction requires separately approved benchmark inputs and a legally obtained, locally indexed paper corpus. Evaluation labels are provisional and were not independently human-reviewed.
