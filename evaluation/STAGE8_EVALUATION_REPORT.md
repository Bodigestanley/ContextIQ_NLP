# ContextIQ Stage 8 — Evaluation Report

**Status: evaluation complete; answer-quality limitations remain.** This work evaluated the existing Stage 1–7 implementation. It did not implement new application features, modify application code, write to the production database, or start Stage 9 or Stage 10.

## Scope and reproducibility

- Corpus: 10 eligible research papers; the uploaded CV was excluded. The read-only database snapshot contained 11 documents, 11 NLP records, 573 semantic chunks, 4 saved comparisons, 9 knowledge runs, 15 trend runs, and 41 research-gap runs.
- Evaluation set: 20 questions (17 answerable, 3 unsupported), with source chunk IDs and provisional reference answers. The JSON file hash is `3746f269eb40c66d1d11ce9cc81a6d693c4229bbd23166ddf388abb3793da54c`.
- The annotations were created for this evaluation and have **not** been independently reviewed by human domain annotators. Retrieval values are exploratory and must not be presented as benchmark-grade estimates. Relevance labels are incomplete; absence from a judgment list is not a negative judgment.
- The evaluation scripts use the existing CPU all-MiniLM-L6-v2 model and stored vectors. No model was retrained or downloaded, no dependency was added, and no paid API was used. Retrieval results save identifiers, page ranges, and scores, not copied passages.
- The complete data, scripts, result JSON, CSV, and SVGs are in [evaluation/README.md](README.md).

## Retrieval and NLP results

TF-IDF and MiniLM were run against the same 571 current research chunks, selected-document scope, questions, and top-5 cutoff. Seventeen answerable questions were scored using the provisional known-relevant chunk IDs:

| Method | Precision@5 | Recall@5 | Hit rate@5 | MRR |
|---|---:|---:|---:|---:|
| TF-IDF | 0.1294 | 0.5882 | 0.6471 | 0.3912 |
| Stored MiniLM embeddings | 0.0706 | 0.3529 | 0.3529 | 0.1931 |

Median warm ranking time was 6.12 ms for TF-IDF and 0.075 ms for MiniLM vector ranking. Encoding all 20 MiniLM queries took 7,405.56 ms in the measured batch. Ranking latency excludes model initialization and query encoding. These rankings do not use the production semantic minimum-similarity cutoff; this is a top-k method comparison, and score scales are not comparable. On this provisional set TF-IDF ranked the judged evidence more often, while stored-vector ranking was faster once query vectors were ready. This small, possibly biased set is not grounds for changing retrieval behavior.

PDF metadata keywords were present for only 5 of 10 papers. Exact normalized overlap between each NLP top-20 keyword list and available PDF metadata averaged precision 0.040, recall 0.142, and F1 0.062. PDF metadata is sparse and is not an exhaustive gold standard, so these are descriptive agreement values, not definitive keyword-extraction accuracy.

No quantitative NER precision/recall is reported: there is no independent span-and-category gold annotation, and saved NLP entities are aggregated without exact text offsets. Qualitative examples show likely category/noise issues, including “AI” labeled GPE and ORG in the cybersecurity review, and “Cloud Computing” labeled PERSON in the orchestration review. This evaluation does not independently adjudicate every entity.

## Real Qwen RAG evaluation

The six pre-registered requests were sent sequentially to the running ContextIQ Assistant API at `127.0.0.1:8000`, configured for the installed local `qwen2.5:3b` model. All six returned HTTP 200, but **all six abstained** with `grounding_status=insufficient_evidence`; none returned citations. This includes four questions provisionally labeled answerable (including a cross-paper question) and two deliberately unsupported questions.

- Grounded answer coverage on these four answerable prompts: **0/4**.
- Abstention on the two unsupported prompts: **2/2**.
- Citation validation: **0 citations to validate**; no answer was counted as a grounded success. The API returned the explicit insufficient-evidence state, rather than unsupported content.
- Generation times in question order R01–R06: **90,998; 127,249; 84,289; 90,246; 81,414; 76,988 ms**. Mean: **91,864 ms**; median: **87,267 ms**. Retrieval times were 32.52–84.87 ms.

The result confirms the existing CPU answer-coverage problem: relevant selected passages and a successful HTTP response did not yield a validated claim. The response is the API's parsed `insufficient_evidence` state, not malformed JSON or a citation rejection: malformed/schema/citation errors return an error response, while this run returned HTTP 200 with the explicit insufficient-evidence field. The service intentionally does not return or log raw Qwen output; the evaluation retains the API's safe abstention text and timing, not raw model output or source passage text. Citation validation was not weakened, citations were not inferred, and abstentions were not counted as successes. Full per-request API responses and timings are in [rag_results.json](rag_results.json) and [rag_metrics.json](rag_metrics.json).

## Existing saved research-intelligence outputs

The exact existing full-corpus Stage 7 runs were reviewed without launching new analysis jobs:

- **Topics/trends:** 10 papers, 5 NMF topics, 4 clusters, silhouette 0.57022, topic diversity 1.0, mean top-term Jaccard overlap 0.0, and topic assignment coverage 10/10. These are internal descriptive/model metrics, not evidence of scientifically valid or temporally established trends. The saved run has 9 year cues and 1 unknown; these remain corpus cues and are not treated as verified metadata.
- **Knowledge:** the saved run reports 100 concepts, 97 shared and 3 unique within this selected corpus, 1,753 entities detected (400 returned), and 2,482 evidence records. The very high shared-concept count and entity outputs have not received independent semantic review; they must not be interpreted as validated cross-paper discoveries.
- **Research-gap candidates:** all 12 candidate evidence references in the selected run resolve to the stored chunk and page. One candidate text was flagged as containing an ellipsis/truncated sentence. Candidates are source-stated limitations/future directions or selected-corpus coverage observations; none establishes novelty in the wider literature. Review details are in [research_gap_review.json](research_gap_review.json).
- **Comparisons:** the three saved comparison results examined contain 14 evidence records, all of which resolve to their saved document and page metadata. Link validity does not prove that the claim follows from the passage. One claim in the saved Attention/BERT comparison states both papers use GLUE; the cited Attention passage discusses translation quality and training cost, while the cited BERT passage mentions GLUE. This claim is unsupported by the linked evidence and is flagged for correction/review. Other claims remain provisional pending domain review. Details are in [saved_analysis_review.json](saved_analysis_review.json).

## Warm API performance

Five repeated read-only requests were measured against the running backend. All five responses for each listed endpoint were HTTP 200 after the saved-comparison URL was corrected to the route actually exposed by the API.

| Endpoint | Median latency |
|---|---:|
| Dashboard overview | 560.43 ms |
| Semantic search | 29.57 ms |
| Saved knowledge result | 154.71 ms |
| Saved trends result | 67.75 ms |
| Saved research-gap result | 80.34 ms |
| Saved comparison result | 4.27 ms |

These are warm local samples, not load or cold-start benchmarks. Details, response sizes, and every status are in [performance_benchmark.json](performance_benchmark.json).

## Verification and data safety

Actual commands and results:

- From `backend/`: `.\.venv\Scripts\python.exe -m pytest -q` — **140 passed in 25.87 s**.
- From the project root: `npm.cmd run build` — **passed** (2,663 modules; 10.53 s). Existing warning: `HeroScene` and `BarChart` bundles exceed 500 kB after minification.
- `npm.cmd audit --json` — **0 vulnerabilities** (0 info, low, moderate, high, or critical).
- From `backend/`: `.\.venv\Scripts\python.exe -m pip check` — **No broken requirements found**.
- Evaluation scripts verified all 20 question IDs and all answerable reference chunk IDs against the read-only database; no missing references were found. Six real model API calls completed. Since all abstained, the citation count was zero.
- Before/after source database counts remained 11 documents, 11 NLP analyses, 573 chunks, 4 comparisons, 9 knowledge runs, 15 trend runs, and 41 gap runs. The evaluation code opened SQLite with `mode=ro` and `query_only=on`; it created no persistent evaluation run in the application database.
- No browser click-through was performed for this evaluation. API performance and real Assistant API calls are verified, but UI rendering, browser console state, and client-side answer presentation are not claimed as Stage 8 browser-verified.

## Limitations and next actions

1. Obtain independent human annotations for retrieval relevance, keyword labels, NER spans/categories, comparison claim support, and gap-candidate quality; then freeze a genuinely held-out set before any tuning.
2. Investigate why Qwen abstains on all four answerable prompts while keeping source-ID and page validation strict. This report does not modify the RAG pipeline.
3. Correct or suppress the unsupported saved comparison claim and review the remaining claims at the source-passage level.
4. Inspect the flagged truncated research-gap candidate and the qualitative NER noise examples.
5. Repeat retrieval and RAG scoring only after the annotation protocol is reviewed. Current scores are a baseline with substantial annotation limitations.

The charts are [retrieval quality](retrieval_quality.svg), [topic coverage](topic_coverage.svg), and [real Qwen request durations](rag_duration.svg). Consolidated metrics are in [consolidated_metrics.json](consolidated_metrics.json) and [metrics.csv](metrics.csv).

**Stage 8 evaluation is complete. Stage 9 and Stage 10 have not been started.**
