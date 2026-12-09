# ContextIQ Stage 8.1 Improvement Report

**Status: targeted changes implemented and verified; evidence-grounded coverage improved but remains imperfect.** This stage preserves the Stage 8 artifacts and SQLite data. Stage 9 and Stage 10 have not been started.

## Baseline and corpus preservation

Stage 8 evaluation inputs, outcomes, metrics, saved-run reviews, report, and configuration were copied to `evaluation/stage8_1/baseline/` before application changes. The original evaluation files remain unchanged. The additional five-question evaluation set was corrected against stored passages, then frozen before the final real-Qwen retest; SHA-256: `4d120accdeddb88ede6bc54b5f47b4c7a043aa01acf378cc3793ffbd905128369`. Its three answerable references resolve to the BERT objectives passage (page 1–2), Transformer architecture passage (page 2), and blockchain Merkle passage (page 3). Its annotations are provisional and have not been independently human reviewed.

Database counts remained at 11 documents, 11 NLP analyses, 573 semantic chunks, 4 comparisons, 9 knowledge runs, 15 trend runs, and 41 research-gap runs. The local embedding model and stored vectors were reused; no PDF, embedding, or database migration was performed.

## Diagnosis and changes

The six original Stage 8 requests had all returned explicit model abstentions, rather than parser or citation-validation failures. Reconstruction against the current indexed chunks showed a retrieval coverage problem as well as model uncertainty: the BERT masked-language-model evidence chunk ranked 17th and was excluded from the original top five; the cross-paper Transformer/BERT request retrieved BERT evidence but no Transformer passage in its original context. For two other answerable requests, the key passage text did reach the context before the old 12,000-character limit, but Qwen still abstained. No raw generation text was retained by the Stage 8 service, so it cannot be retrospectively inspected.

Changes made:

- Reduced Assistant context from 12,000 to 8,000 characters, with a configurable `RAG_ASSISTANT_CONTEXT_CHARS` setting.
- For explicitly selected multi-paper Assistant requests where selected paper count does not exceed `top_k`, reserve the best above-threshold passage from each selected paper before filling remaining slots by semantic rank. Single-paper requests and ordinary Semantic Search ranking are unchanged.
- Shortened and clarified the Qwen prompt: answer only from supplied untrusted passages, give concise supported claims, cite exact IDs, avoid invented information, and abstain only when no passage supports any part.
- Return retrieved excerpts as explicitly labeled extractive previews on model abstention; they remain separate from generated answers and citations.
- Tightened comparison output to require paper-specific assertions, document attribution, and evidence IDs. Added checks for mismatched benchmark/entity anchors and assertion roles such as proposed, used, evaluated, or related work. This is a targeted guard, not a general semantic entailment model.
- A real unsupported-question run revealed Qwen treating retrieved label `C1` as the grant number. The validator now rejects a reserved citation label when used as factual claim text, and emits a safe failure-category log. A follow-up real-Qwen request confirmed the claim was rejected with HTTP 502 and no answer/citations returned.

The retriever and diagnostics do not log source passages or raw model output. The first R05 output was rejected after model output parsing; its exact validator subtype was not retained by the pre-category-logging request.

## Retrieval comparison

The offline experiment used the same 571 current research chunks, selected-document scopes, stored MiniLM vectors, queries, and provisional relevance labels. TF-IDF used scikit-learn (up to 100,000 features, 1–2 grams, sublinear TF). RRF used constant `k=60`, candidate depth 100 from each list, no score cutoff, and deterministic document/chunk tie breaks. Missing items in one list contributed zero. The lexical index was built once for the run (454 ms). Median query latencies include TF-IDF query ranking, MiniLM query embedding plus ranking, or both plus fusion as appropriate; query-embedding median was 14.9 ms.

| Dataset / method | P@1 | P@3 | P@5 | Recall@1 | Recall@3 | Recall@5 | Hit@1 | Hit@3 | Hit@5 | MRR* | Median ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 8 diagnostic — TF-IDF | .2353 | .1569 | .1294 | .2353 | .4706 | .5882 | .2353 | .4706 | .6471 | .4245 | 4.86 |
| Stage 8 diagnostic — MiniLM | .1176 | .0784 | .0706 | .1176 | .2353 | .3529 | .1176 | .2353 | .3529 | .2418 | 15.16 |
| Stage 8 diagnostic — RRF | .2353 | .1176 | .0824 | .2353 | .3529 | .4118 | .2353 | .3529 | .4118 | .3640 | 19.87 |
| Frozen additional — TF-IDF | .0000 | .2222 | .1333 | .0000 | .6667 | .6667 | .0000 | .6667 | .6667 | .2525 | 4.76 |
| Frozen additional — MiniLM | .3333 | .2222 | .1333 | .3333 | .6667 | .6667 | .3333 | .6667 | .6667 | .5133 | 14.41 |
| Frozen additional — RRF | .6667 | .2222 | .1333 | .6667 | .6667 | .6667 | .6667 | .6667 | .6667 | .6842 | 19.11 |

\* MRR is over the experiment's full candidate list (up to depth 100), not MRR@5. Stage 8's previously published aggregate MRR uses its original method and remains preserved separately.

RRF improves some top-rank values on the tiny five-question additional set but does not improve Stage 8 diagnostic recall or precision at 5 over TF-IDF, and costs more latency than either individual ranking run. It is therefore **not integrated** into production. MiniLM remains the production retriever; the targeted selected-paper coverage rule addresses the demonstrated cross-paper gap without changing Semantic Search. These provisional labels are incomplete and scores are exploratory, not benchmark-grade.

## Real Qwen retest

The six original questions were sent sequentially to the local `qwen2.5:3b` Assistant API after the retrieval/prompt changes. Citation metadata returned on successful responses matched retrieved chunks, selected documents, and stored page ranges. Structural mapping does not establish semantic support; the provisional answer review is below.

Successful response citations resolved as follows: R01 page 4; R02 pages 1–2; R03 pages 1 and 3; R04 pages 1, 3, and 14; initial R06 page 2. R05 returned no citations. Structural mapping does not establish semantic support.

| ID | Expected | HTTP | Generation ms | Result after source review |
|---|---|---:|---:|---|
| R01 | Answerable | 200 | 68,109 | Incomplete: repeats that MLM uses context but does not explain how context is used. Citation metadata resolves. |
| R02 | Answerable | 200 | 67,036 | Supported: Transformer, attention in place of recurrence, and parallelization trace to cited pages 1–2. |
| R03 | Answerable | 200 | 53,696 | Supported: transaction processing through leaf nodes traces to the cited page 3 passage. |
| R04 | Answerable | 200 | 62,922 | Mixed: the attention/context comparison is supported by both papers; an added fine-tuning comparison is not supported as a Transformer/BERT comparison. |
| R05 | Unsupported | 502 | Not returned | Output was rejected after Qwen generated a claim; no answer or citation was returned. Exact rejection subtype is unavailable for this request. |
| R06 | Unsupported | 200 initially | 50,024 | Unsafe false claim: Qwen used retrieved ID `C1` as the supposed grant number. The focused check below prompted a validator fix. |

After adding the reserved-ID guard, the exact R06 question was repeated once against real Qwen (one extra bounded request): HTTP 502, 22,388 ms total, with the clear error “unvalidated citation marker”; backend logs confirmed `retrieved source identifier used as claim content`. No answer or citation escaped validation. The original six-request record was retained unchanged apart from adding provisional review categories; the follow-up is saved separately.

**Coverage assessment:** Stage 8 baseline was 0/4 provisionally answerable questions with supported answers and 2/2 unsupported questions abstained. In the post-change six-request run, R02 and R03 were supported (2/4); R01 was incomplete and R04 contained an unsupported extra claim. R05 failed closed with an error. R06 produced one unsafe response before the demonstrated guard fix, then was blocked in the follow-up. This is measurable coverage improvement but does **not** meet an all-claims-grounded reliability bar. The two post-change unsupported requests did not produce an accepted answer after the guard check; however they resulted in validation errors rather than clean model abstentions. No extractive preview was returned in these six results. Total API latency ranged from 50.7 s to 80.1 s for the six requests; R01's first cold MiniLM load contributed 10.99 s of its 10.99 s retrieval phase. Qwen generation ranged from 50.0 s to 68.1 s for requests that returned a generation time.

Per-request outputs, timings, citation hashes and provisional support review are in `evaluation/stage8_1/rag_results_after.json`; the targeted repeat is `evaluation/stage8_1/rag_r06_guard_check.json`. No answer from a rejected request is counted as a generated success.

The measured retrieval and RAG coverage chart is `evaluation/stage8_1/stage8_1_metrics.svg` and can be regenerated with `evaluation/stage8_1/build_chart.py`.

## Comparison grounding

The historical Attention/BERT “both use GLUE” claim remains preserved and flagged; it is not rewritten. The evidence validator previously established only structural citation membership, allowing one paper's cited benchmark mention to be generalized to both papers. New model output requires per-paper evidence assertions; cited evidence must belong to that paper, technical/benchmark anchors must be present in its passage, and role cues are checked against source wording. A regression test reproduces the unsupported GLUE attribution. This reduces the demonstrated failure mode but does not establish full semantic entailment; historical saved comparisons still require human review.

## Verification

- Focused RAG, Assistant API, semantic retrieval and comparison tests: **54 passed** before the final reserved-ID guard; focused RAG tests after the guard: **15 passed**.
- Complete backend suite after all code changes: **145 passed in 24.33 s**.
- `npm.cmd run build`: **passed** (2,663 modules). Existing bundle-size warning remains for `HeroScene` and `BarChart` (>500 kB).
- `npm.cmd audit --json`: **0 vulnerabilities**.
- Backend `.venv\Scripts\python.exe -m pip check`: **No broken requirements found**.
- Local HTTP smoke checks returned 200 for the frontend `/`, `/app`, and all existing workspace route paths, and for backend `/openapi.json`. These are HTTP/SPA fallback checks, not browser rendering. No browser-control runtime was available, so no browser console, rendered state, or click-through is claimed.
- SQLite verification after real requests: same 11 documents, 11 NLP analyses, 573 semantic chunks, 4 comparisons, 9 knowledge runs, 15 trend runs, and 41 gap runs.
- Baseline and new evaluation outputs are separate. The original Stage 8 tests and comparisons were not rewritten.

## Remaining limitations and readiness

RAG still produces incomplete answers, unsupported extra claims, or validation errors on this small CPU-local corpus. Structural citation checks prove IDs/pages map to retrieved passages, not that every sentence is entailed. The comparison anchor/role checks are heuristic. The frozen question annotations are provisional, retrieval judgments are incomplete, and the five-question set is too small for broad claims. Qwen's real request latency remains roughly 50–70 seconds per generation. No automatic extractive fallback appears in the tested outputs. Use answers with source review until a larger independently annotated evaluation demonstrates reliable claim-level grounding.

**Stage 8.1 is complete as a bounded improvement and verification pass. Stage 9 and Stage 10 have not been started.**

## Files changed or added

- Application/configuration: `backend/app/core/config.py`, `backend/.env.example`, `backend/app/api/assistant.py`, `backend/app/schemas/assistant.py`, `backend/app/services/rag.py`, `backend/app/services/semantic/retrieval.py`, `backend/app/services/comparison.py`, and `src/pages/workspace/AssistantPage.jsx`.
- Regression coverage: `backend/tests/test_rag_services.py`, `backend/tests/test_assistant_api.py`, `backend/tests/test_semantic_services.py`, and `backend/tests/test_comparison_services.py`.
- Evaluation artifacts and scripts: `evaluation/stage8_1/` including preserved baseline copies, the corrected/frozen additional set, retrieval/context diagnostics, TF-IDF/MiniLM/RRF results, six real Qwen responses, the R06 guard check, and SVG chart.
- Documentation: this report, the archived development progress log, and `README.md` in this directory.
