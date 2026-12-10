# ContextIQ Academic Project Report

## Preliminary pages

### Title page

**ContextIQ: AI-Powered Research Paper Analyzer and Knowledge Discovery System**

| Submission field | Editable value |
|---|---|
| Student name | `[STUDENT NAME]` |
| Registration number | `[REGISTRATION NUMBER]` |
| University | `[UNIVERSITY NAME]` |
| Department | `[DEPARTMENT NAME]` |
| Degree | `[DEGREE / PROGRAMME]` |
| Supervisor | `[SUPERVISOR NAME AND TITLE]` |
| Academic session | `[ACADEMIC SESSION]` |
| Submission date | `[DATE]` |

### Declaration template

I, `[STUDENT NAME]`, declare that this project report, titled **ContextIQ: AI-Powered Research Paper Analyzer and Knowledge Discovery System**, is my work except where sources are acknowledged. I have identified reused software, research papers, datasets, and other materials in the references. The reported measurements describe the stated implementation and evaluation; they are not claims of independently certified research accuracy.

Signature: `[STUDENT SIGNATURE]`  Date: `[DATE]`

### Certificate template

This is to certify that `[STUDENT NAME]`, registration number `[REGISTRATION NUMBER]`, completed the project titled **ContextIQ: AI-Powered Research Paper Analyzer and Knowledge Discovery System** under my supervision during `[ACADEMIC SESSION]`.

Supervisor: `[NAME / SIGNATURE / DATE]`  Department/University: `[INSTITUTION]`

> This is an unapproved template. It is not a certificate or institutional endorsement until completed and authorized by the institution.

### Acknowledgement template

`[Write a personal acknowledgement. Name people or institutions only with their permission and after confirming the wording.]`

### Abstract and keywords

See [Project Abstract](PROJECT_ABSTRACT.md).

### Table of contents

1. [Introduction](#chapter-1--introduction)
2. [Literature Review](#chapter-2--literature-review)
3. [Requirements Analysis](#chapter-3--requirements-analysis)
4. [System Architecture and Design](#chapter-4--system-architecture-and-design)
5. [NLP Methodology and Algorithms](#chapter-5--nlp-methodology-and-algorithms)
6. [System Implementation](#chapter-6--system-implementation)
7. [Experimental Methodology](#chapter-7--experimental-methodology)
8. [Results and Discussion](#chapter-8--results-and-discussion)
9. [Testing and Verification](#chapter-9--testing-and-verification)
10. [Limitations and Future Scope](#chapter-10--limitations-and-future-scope)
11. [Conclusion](#chapter-11--conclusion)
12. [References](REFERENCES.md)
13. [Appendices](#appendices)

### List of figures

| Figure | Title |
|---|---|
| 1 | Overall system architecture — [diagram](diagrams/01_system_architecture.mmd) |
| 2 | PDF ingestion workflow — [diagram](diagrams/03_pdf_ingestion.mmd) |
| 3 | NLP processing pipeline — [diagram](diagrams/02_nlp_pipeline.mmd) |
| 4 | Semantic indexing and retrieval — [diagram](diagrams/04_semantic_pipeline.mmd) |
| 5 | Assistant RAG sequence — [diagram](diagrams/05_rag_sequence.mmd) |
| 6 | Paper comparison workflow — [diagram](diagrams/06_comparison.mmd) |
| 7 | Knowledge extraction — [diagram](diagrams/07_knowledge.mmd) |
| 8 | Topic modelling and clusters — [diagram](diagrams/08_trends.mmd) |
| 9 | Research-gap candidates — [diagram](diagrams/09_research_gaps.mmd) |
| 10 | Database entities — [diagram](diagrams/10_database_erd.mmd) |
| 11 | User interactions — [diagram](diagrams/11_use_cases.mmd) |
| 12 | High-level data flows — [diagram](diagrams/12_data_flow.mmd) |
| 13 | Stage 8 original retrieval quality — [figure](figures/stage8_retrieval_quality.svg) |
| 14 | Stage 8 real-Qwen request durations — [figure](figures/stage8_rag_durations.svg) |
| 15 | Stage 8.1 retrieval and supported-answer summary — [figure](figures/stage8_1_metrics.svg) |

### List of tables

1. Functional and quality requirements — Chapter 3.
2. Runtime/data model summary — Chapter 4.
3. Stage 8 original retrieval results — Chapter 8.
4. Stage 8.1 diagnostic retrieval results — Chapter 8.
5. Stage 8 and Stage 8.1 Assistant outcomes — Chapter 8.
6. Verification checks — Chapter 9.

### List of abbreviations

| Term | Meaning |
|---|---|
| API | Application Programming Interface |
| CPU | Central Processing Unit |
| IDF | Inverse Document Frequency |
| K-Means | K-means clustering algorithm |
| LLM | Large Language Model |
| MRR | Mean Reciprocal Rank |
| NER | Named Entity Recognition |
| NMF | Non-negative Matrix Factorization |
| NLP | Natural Language Processing |
| PCA | Principal Component Analysis |
| PDF | Portable Document Format |
| RAG | Retrieval-Augmented Generation |
| RRF | Reciprocal Rank Fusion |
| SQLite | Embedded relational database engine |
| TF-IDF | Term Frequency–Inverse Document Frequency |
| UI | User Interface |

---

## Chapter 1 — Introduction

### 1.1 Background and motivation

Scientific publishing creates a large and growing body of technical material. A research workflow may require reading papers that differ in terminology, structure, evaluation design, and domain. Manually finding a particular method, dataset, limitation, or definition across a folder is time-consuming. A keyword match can also miss semantically related phrasing, while semantic similarity can retrieve text that is related in topic but does not answer the question. Comparing several papers compounds the problem: a finding attributed to one paper must not be generalized to another without evidence from both.

ContextIQ was developed as a local research-paper workspace. It combines PDF organization and page-aware extraction with common NLP features, vector retrieval, saved multi-paper analysis, and an evidence-oriented local Assistant. It aims to help a user locate and inspect material, not to replace reading, peer review, or expert synthesis.

### 1.2 Problem statement

Researchers need practical support to search and organize papers, inspect extracted language features, compare papers, and navigate candidate cross-paper relationships. Existing file folders and keyword search provide limited integrated analysis. Unconstrained generative answers risk inventing claims or misleading citations. ContextIQ addresses these workflow needs with local processing, database persistence, retrieval and passage references, while exposing uncertainty and limitations.

### 1.3 Objectives

1. Store PDFs and extract selectable text with page references.
2. Calculate document-level token, keyword, entity, abstract, and TF-IDF features.
3. Index paper chunks using a pinned local sentence-embedding model.
4. Search and display matched passages with source metadata.
5. Generate local Assistant responses from retrieved passages with structural citation checks.
6. Compare selected papers and save evidence-linked results.
7. Provide corpus-scoped concept, topic, clustering, and research-gap exploration.
8. Preserve inputs, processing state, and saved analysis records in local storage.
9. Evaluate software behavior and document observed retrieval and generation quality without overstating the results.

### 1.4 Scope

The application handles selectable-text PDFs. It provides React routes for a landing page and research workspace. The backend is FastAPI with SQLite and local files. NLP, semantic models, and local Ollama can run on CPU. Research insights are corpus-scoped; no external citation database, OCR, cloud model API, or third-party vector database is implemented. The RAG and research-gap capabilities are experimental decision-support outputs, not academically validated answers or novelty determinations.

### 1.5 Expected benefits

ContextIQ reduces repetitive document navigation, offers reusable saved analyses, and makes it easier to inspect source passages. The evaluated academic workflow uses local storage and inference in an unauthenticated, single-user mode that should remain loopback-only. A later private Tailscale demonstration mode applies an identity allow-list and per-user data partitioning; it is separate from the evaluated results and has not received an independent production security review.

## Chapter 2 — Literature Review

### 2.1 NLP and information retrieval

NLP methods represent, normalize, and analyze human language. Basic tokenization, stop-word filtering, stemming, lemmatization, keyword counts, and named entity recognition provide useful summaries, but their outputs depend on the language model, vocabulary, document quality, and context. TF-IDF remains a transparent lexical baseline: frequent terms in a document receive weight, tempered by how common the terms are across a collection. The foundational information-retrieval treatment by Robertson discusses theoretical arguments for IDF and TF-IDF [9].

### 2.2 Transformer and contextual representations

The Transformer uses self-attention rather than recurrence as its central sequence mechanism [1]. BERT applies bidirectional Transformer encoding and masked language model pretraining [2]. Sentence-BERT adapts pretrained Transformers to produce sentence embeddings useful for cosine-comparable sentence similarity [3]. MiniLM uses self-attention distillation to compress Transformer representations [4]. ContextIQ uses the published `all-MiniLM-L6-v2` sentence-transformers artifact; it does not train or fine-tune that model [5].

Dense semantic retrieval captures some paraphrastic relationships that lexical overlap misses, but similarity is not calibrated relevance, entailment, or evidence support. The Stage 8 comparison on this project’s provisional judgments found that a simple TF-IDF baseline retrieved judged chunks more reliably at top five than MiniLM. That is a result for the project’s small annotations and corpus, not a universal result about lexical and dense retrieval.

### 2.3 Topic and cluster analysis

Non-negative matrix factorization approximates a nonnegative term-document matrix as products of lower-rank nonnegative factors; it has been used for parts-based and textual representations [6]. K-Means partitions vectors by minimizing within-cluster squared distance [7]. PCA projects centered data onto orthogonal variance directions [8]. ContextIQ uses these methods as descriptive views of selected documents. They are unsupervised groupings; topic names, cluster membership, and two-dimensional distances do not prove scientific coherence.

### 2.4 Retrieval-augmented generation and rank fusion

RAG supplies retrieved material to a language model at inference time to combine parametric generation with external knowledge [10]. In this application, only a bounded set of selected local passages is supplied to local Qwen; all document/page fields are joined from SQLite. Structural citation validation is useful but cannot prove that a sentence follows from a passage. Stage 8.1 measured reciprocal-rank fusion (RRF), a rank-list combination method [11], but did not deploy it because this experiment did not justify the extra latency.

### 2.5 Methodological references versus evaluation corpus

The papers cited in this chapter explain methods and are listed in `docs/REFERENCES.md`. They are not asserted to be the same set as the application’s 10-paper evaluation corpus. The corpus is a local user dataset covering AI/ML, cybersecurity, cloud, IoT, and blockchain. Evaluation labels are provisional and no private document contents are reproduced in this report.

## Chapter 3 — Requirements Analysis

### 3.1 Functional requirements

| ID | Requirement | Implemented behavior |
|---|---|---|
| FR-1 | Upload and manage research PDFs | Validates PDF, stores file, extracts selectable page text, lists/details/deletes records. |
| FR-2 | View page-aware extracted text | Document text API returns stored page text. |
| FR-3 | Run NLP analysis | Saves a versioned analysis record; returns capability/warning state. |
| FR-4 | Index and search papers | Explicit local semantic indexing and selected-corpus search. |
| FR-5 | Ask document questions | Local Qwen response is based on retrieved passages and structurally validated. |
| FR-6 | Compare papers | Saves asynchronous comparison outputs and source evidence. |
| FR-7 | Explore shared knowledge | Saves concept/entity/evidence analysis and bounded graph. |
| FR-8 | Explore topics and clusters | Saves NMF topics, K-Means clusters, PCA view, and corpus cues. |
| FR-9 | Review gap candidates | Saves section-aware candidates with page-linked evidence and ranking breakdown. |
| FR-10 | Review corpus status | `/api/dashboard/overview` reads current stored state and selected compatible runs. |

### 3.2 Non-functional requirements

- **Local-first:** PDFs, SQLite, and model caches are stored locally. Ollama is restricted to loopback by server configuration.
- **Traceability:** extracted pages/chunks and most analysis outputs retain document/page IDs or evidence references.
- **Persistence:** records survive backend restarts; run history is saved in SQLite.
- **Bounded work:** upload, text-size, document, chunk, graph, feature, output, and context limits are configurable or enforced.
- **Usability:** separate workspace pages present source passages, saved runs, and warnings.
- **Reliability:** invalid states and dependency fallbacks are surfaced; background processing is bounded to one active run per service/process for several analyses.
- **Performance:** local embedding and 3B-parameter CPU inference keep the deployment self-contained but produce noticeable delays.

### 3.3 Runtime/software requirements

Verified in the current development environment: Windows, Python 3.11.9, Node.js 24.14.0, npm 11.9.0. `package.json` declares React 18, React Router DOM 7.18.7, Vite 6, Axios, Framer Motion, React Three Fiber/Three.js, Lucide React, and Recharts. `backend/requirements.txt` specifies FastAPI, Uvicorn, SQLAlchemy, Pydantic, PyMuPDF, NLTK 3.10.4, spaCy 3.8.18, scikit-learn 1.9.1, NumPy, sentence-transformers 6.3.0, and Torch 2.10.0. Some backend requirements are ranges rather than exact pins; consult the environment’s installed packages for a strict reproducibility record.

Optional local assets: spaCy `en_core_web_sm` and NLTK `punkt_tab`/English stop-word data; pinned embedding model revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; Ollama model `qwen2.5:3b` for generation. Model downloads are separate setup actions, not automatic service behavior.

### 3.4 Hardware and feasibility

The implementation is designed for CPU execution; GPU is not required. The actual evaluation used CPU inference, but the CPU model, memory capacity, storage capacity, and clock rate were not captured in the saved report, so no precise hardware specification is asserted. PyTorch/Sentence Transformers and Qwen increase memory pressure. The database and local PDF storage avoid a cloud-storage dependency. On a constrained machine, NLP text limits, embedding batch size, selected-paper count, and analysis scope should be reduced. CPU LLM generation may take tens of seconds or more.

### 3.5 Privacy and use cases

The user uploads and organizes papers, runs local analyses, searches passages, asks evidence-bound questions, compares papers, and reviews corpus-level outputs. No account/authentication layer is present. Bind the API and frontend to loopback for personal/local use. Restrict CORS to the intended local origins. Protect `.env`, the SQLite file, PDF storage, extracted text, backups, and model cache. No security certification or multi-tenant isolation is claimed.

## Chapter 4 — System Architecture and Design

### 4.1 Components

The browser application is a React single-page application built by Vite. React Router maps `/` to the animated landing page and `/app/*` to lazy-loaded workspace pages. Axios calls a shared API client (`src/services/documentsApi.js`) with a default local base URL. FastAPI assembles route modules in `backend/app/main.py`, configures CORS and lifecycle behavior, and exposes `/docs` and `/openapi.json`. SQLAlchemy maps local SQLite entities. PyMuPDF and NLP/semantic services execute in the backend process. Ollama is a separate local inference service.

Diagram source: [01_system_architecture.mmd](diagrams/01_system_architecture.mmd). Render the Mermaid source in a compatible editor to include it as a figure in an exported report.

### 4.2 Data stores and model boundaries

SQLite stores document metadata, full extracted text, versioned NLP outputs, semantic jobs/chunks, and saved comparison/knowledge/trend/gap runs. Original PDF files and page-level extraction JSON are in the configured storage directory (`backend/storage/uploads` and `backend/storage/extracted_text` by default). Embeddings are float32 bytes in SQLite, not an external vector DB. NLTK, spaCy, embedding, and Ollama assets are local runtime dependencies/caches. No cloud API is used by the application.

### 4.3 Processing modes

Upload is an `async` route that streams into a temporary file, validates/extracts, writes file/text artifacts, and commits a document. NLP analysis is a synchronous route computation run in FastAPI’s sync worker context. Semantic indexing, comparison, knowledge, trend, and research-gap run endpoints submit FastAPI `BackgroundTasks` work and return a queued/running record; this is in-process background execution, not a durable external task queue. A process restart can fail/recover queued records; it does not preserve an execution queue. Assistant generation is a synchronous request using local Ollama, with a process-local single-generation lock; the frontend allows a longer request timeout.

### 4.4 Physical data model

The application initializes tables additively with SQLAlchemy `create_all`; this is not a versioned database migration framework. `NLPAnalysis`, `SemanticIndexJob`, and `SemanticChunk` have explicit `documents` foreign keys (and document relationships/cascade handling). Saved comparison and corpus analysis records store selected `document_ids` and source fingerprints as JSON; they do not use per-document relational join tables. The ERD labels this distinction.

## Chapter 5 — NLP Methodology and Algorithms

The implementation details, equations, pseudocode, variant settings, file locations, and limitations are specified in [NLP Methodology](NLP_METHODOLOGY.md). In brief, it applies Unicode normalization, NLTK token/sentence segmentation with a regex fallback, stop-word filtering, Porter stemming, optional spaCy lemmatization/NER, frequency keywords, scikit-learn TF-IDF, local MiniLM sentence embeddings, cosine ranking, NMF, K-Means, PCA, rule-based concept and gap-candidate extraction, and evidence-bounded RAG. RRF appears only in offline evaluation.

## Chapter 6 — System Implementation

| Module | Route/UI | Inputs and processing | Outputs / current caveat |
|---|---|---|---|
| Landing page | `/`, `LandingPage.jsx`, `HeroScene.jsx` | Product overview, animated 3D scene and motion. | Navigation into workspace; marketing copy is not evaluation evidence. |
| Research workspace | `/app/*`, `WorkspaceLayout.jsx` | Shared sidebar/layout; lazy route pages. | Navigation and responsive UI. |
| Documents | `/app/documents`, `DocumentsPage.jsx` | Upload/selectable PDF, list, page text, delete. | Local metadata and files; scanned text is not OCRed. |
| NLP | `/app/nlp`, `NLPPage.jsx` | Existing extracted text through NLTK/spaCy/sklearn. | Saved statistics, terms, entities, TF-IDF, abstract; model quality varies. |
| Semantic Search | `/app/search`, `SemanticSearchPage.jsx` | Indexed chunks, local query embedding and cosine ranking. | Page-aware passages; similarity is not confidence. |
| Research Assistant | `/app/assistant`, `AssistantPage.jsx` | Retrieved passages into local Qwen JSON generation. | Validated links/errors/abstention; Stage 8.1 shows incomplete/unsupported outputs. |
| Paper Comparison | `/app/compare`, `ComparePage.jsx` | Select 2–5 eligible indexed/NLP-ready papers; saved job with per-paper evidence. | Similarity, shared/unique keywords, model comparison; heuristics do not prove entailment. |
| Knowledge Discovery | `/app/knowledge`, `KnowledgePage.jsx` | Saved NLP entities/keywords and page-aware chunks; optional findings enrichment parameter exists in request. | Corpus concept/entity evidence and bounded graph; co-occurrence is not causality. |
| Research Trends | `/app/trends`, `TrendsPage.jsx` | Selected eligible document texts and existing chunk embeddings. | TF-IDF/NMF topics, K-Means, PCA and weak publication-year cues. |
| Research Gaps | `/app/research-gaps`, `ResearchGapsPage.jsx` | Section-aware rule extraction, compatible saved knowledge/trends and evidence. | Ranked candidates only; local LLM refinement is explicitly disabled by endpoint. |
| Research Insights | `/app/insights`, `InsightsPage.jsx` | Existing illustrative/sample data. | Clearly labeled example charts; not derived from corpus. |
| Dashboard | `/app`, `OverviewPage.jsx` | Read-only API snapshot of current DB/saved compatible runs. | Counts, NLP/index states, comparison/knowledge/trend/gap summaries. |
| Settings | `/app/settings`, `SettingsPage.jsx` | Local status/config display. | No account or cloud controls. |

Source of truth for routes and request/response fields: [API Documentation](API_DOCUMENTATION.md) and backend OpenAPI at `/openapi.json`.

## Chapter 7 — Experimental Methodology

The Stage 8 corpus consists of 10 eligible research papers spanning several stored categories, with 265 pages and 571 research chunks. The SQLite library has 11 documents total and 573 semantic chunks; one stored CV is preserved but excluded from paper analytics. The saved corpus includes papers on AI/ML, cybersecurity, cloud, IoT, and blockchain. No private CV text or source PDF contents are reproduced.

The Stage 8 retrieval file contains 20 queries (17 provisionally answerable and 3 unsupported) with incomplete, agent-created relevant chunk IDs; the independent-human review flag is unresolved. The six-question RAG subset has four answerable and two intentionally unsupported prompts. Stage 8.1 added a frozen five-question set (three answerable/two unsupported), with provisional reference answers/chunks. Its annotations were not independently reviewed. The retrieval evaluation used TF-IDF, stored MiniLM vectors with the pinned local model, and an offline RRF experiment; the actual Assistant tests used live local Qwen through the API. Regression tests are software tests and are not the evaluation relevance labels.

Metrics and experimental configs are defined in [Testing and Evaluation](TESTING_AND_EVALUATION.md). Saved official Stage 8 numbers and separately measured Stage 8.1 diagnostic numbers are reported separately; different candidate depths, query sets, and implementations must not be combined into a single score.

## Chapter 8 — Results and Discussion

### 8.1 Stage 8 retrieval baseline

The official saved Stage 8 artifact reports 17 answerable provisional queries. At top five, TF-IDF obtained Precision 0.1294, Recall 0.5882, Hit Rate 0.6471, reciprocal rank 0.3912; MiniLM obtained 0.0706, 0.3529, 0.3529, and 0.1931. Median warm ranking time, excluding query-vector generation and startup, was 6.12 ms and 0.075 ms respectively. The Stage 8 batch query embedding took 7,405.56 ms for the evaluation set. These are exploratory scores under incomplete labels; unjudged chunks are not known negatives.

### 8.2 Stage 8.1 matched retrieval experiment

The separate Stage 8.1 diagnostic evaluated the same 20 Stage 8 questions with top 1/3/5 metrics and MRR over a candidate list up to depth 100. TF-IDF/MiniLM/RRF P@5 were 0.1294/0.0706/0.0824; R@5 0.5882/0.3529/0.4118; Hit@5 0.6471/0.3529/0.4118; MRR 0.4245/0.2418/0.3640. Median latencies were 4.86/15.16/19.87 ms, including query embedding where applicable. The five-question frozen set had P@5 0.1333 for all methods, Recall@5 0.6667 for all methods, and Hit@5 0.6667 for all; top-rank and MRR values varied. Its tiny sample is unsuitable for method selection. RRF was not adopted because it did not justify added latency on the main diagnostic set. The chart and full @1/@3/@5 table are in [Stage 8.1 report](../evaluation/STAGE8_1_IMPROVEMENT_REPORT.md).

### 8.3 RAG outcomes by configuration

| Run | Answerable questions with source-reviewed correct answers | Unsupported prompts | Interpretation |
|---|---:|---:|---|
| Original Stage 8 six-request baseline | 0/4 | 2/2 abstained | All six returned the explicit insufficient-evidence state; no citations. |
| Stage 8.1 six-request diagnostic after retrieval/prompt changes | 2/4 | One output validation error; one unsafe source-label claim was initially accepted | R02 and R03 were supported; R01 was incomplete; R04 included an unsupported extra claim. The later R06 guard check rejected the source-label-as-grant claim with HTTP 502. |

The final guard configuration was **not** retested across all six requests. The targeted R06 repeat is reported separately and must not be combined as though it were a complete final-configuration dataset. Structural source ID/page mapping succeeded for the citations that were returned, but R01 and R04 illustrate why such mapping is not semantic validation. R05 closed with an output-validation error, not a successful answer. The R06 reproduction confirmed an unsafe accepted output before the fix; the follow-up request after the guard returned HTTP 502 and no answer. Stage 8.1 generation times ranged roughly 50–68 seconds for responses with recorded generation times, except for the R01 cold embedding-model initialization in the retrieval interval.

### 8.4 Research intelligence and dashboard

The reviewed saved corpus runs report five NMF topics, four K-Means clusters, silhouette 0.57022, 10/10 dominant-topic coverage, 100 normalized concepts (97 shared and 3 unique within the selected corpus), 1,753 entities detected (400 returned), 2,482 evidence records, 111 graph nodes, 250 edges, and 12 research-gap candidates. Topic diversity was reported as 1.0 and mean top-term Jaccard overlap as 0.0. These are computed properties of saved runs, not ground-truth quality measures. All 12 inspected gap evidence references resolved, but one candidate had a truncation/fragment flag. The historical comparison containing a claim that both Attention and BERT used GLUE remains flagged as unsupported; it has not been rewritten.

Five warm read-only API samples in the Stage 8 benchmark measured dashboard overview median 560.43 ms (mean 512.61 ms), Semantic Search 29.57 ms, saved knowledge 154.71 ms, saved trends 67.75 ms, saved gaps 80.34 ms, and saved comparison 4.27 ms. These local warm samples are not a load test.

## Chapter 9 — Testing and Verification

The backend has unit/service tests and API integration tests using temporary databases and files; the suite covers document upload/extraction, NLP capability states, semantic indexing/retrieval, Assistant parsing/validation, and saved intelligence run behavior. A Stage 8.1 regression test covers citation-label-as-factual-content rejection and comparison evidence attribution. The most recent recorded Stage 8.1 checks were 145 backend tests passed, production Vite build passed, zero npm audit vulnerabilities, and no broken Python requirements. Build output included existing `HeroScene` and `BarChart` bundle-size warnings.

Stage 7.6 previously performed a headless Chrome browser workflow: the saved report states that 12 routes loaded, key navigation was exercised, and no browser exceptions/network failures were recorded; it also used an isolated temporary DB for upload/NLP/index/delete. This is historical Stage 7.6 verification, not a current Stage 9 browser test. Stage 8.1 tested HTTP SPA paths and APIs but lacked browser-control runtime, so visual rendering and console behavior were not verified then. The five-passed regression suite does not establish perfect NLP accuracy.

## Chapter 10 — Limitations and Future Scope

The research corpus is small. Labels are provisional and incomplete. General English NER and tokenization can misclassify scientific acronyms and terms; PDF extraction can lose layout and scanned-page text; uploaded metadata is sparse. Dense similarity can rank an adjacent but non-answering passage. The Assistant’s 3B local model may abstain, under-answer, include unsupported material, or misuse reserved citation labels. Citation-ID/document/page checks and heuristic guards do not prove entailment. Research-gap candidates are source/corpus observations, not proven novelty outside the selected corpus. NMF/K-Means results are descriptive; detected years can be weak cues rather than verified publication dates. CPU generation is slow. Frontend hero/chart bundles exceed the Vite warning threshold. Authentication is absent, and exposure beyond loopback is inappropriate.

Future work may evaluate larger independent human-labeled corpora, domain-specific NER/embeddings, OCR/layout extraction, claim-level evidence checking, improved retrieval/reranking, more capable local inference on suitable hardware, expert review, authentication, and scalable indexing. These are proposals, not implemented features. Details are in [Limitations and Future Scope](LIMITATIONS_AND_FUTURE_SCOPE.md).

## Chapter 11 — Conclusion

ContextIQ implements a local end-to-end research document workflow: PDF persistence and selectable extraction, NLP feature calculation, page-aware sentence embedding search, local RAG, saved comparisons, concept/evidence graphs, NMF topics, embedding clusters, and rule-based gap candidates. It also provides dashboard summaries and source links that support human inspection. Its local design is useful for a bounded corpus and avoids paid inference APIs.

Evaluation shows the practical limits of small, unreviewed labels and local generation. TF-IDF outperformed MiniLM at top five on the provisional Stage 8 set. The RRF alternative did not justify deployment. Stage 8.1 produced two source-reviewed answers out of four provisionally answerable questions, while revealing incomplete and unsupported claims and a citation-label failure. A targeted guard blocked the reproduced label misuse, but the full six-question set was not rerun on that final guard configuration. ContextIQ therefore supports assisted research exploration, not autonomous literature review, verified novelty claims, or unrestricted production use.

## Appendices

- [Appendix A: endpoint list](API_DOCUMENTATION.md)
- [Appendix B: algorithms and evaluation examples](NLP_METHODOLOGY.md), [Testing and Evaluation](TESTING_AND_EVALUATION.md)
- [Appendix C: installation](INSTALLATION_GUIDE.md)
- [Appendix D: demonstration](DEMO_WORKFLOW.md)
- [Appendix E: 45 viva prompts](VIVA_PREPARATION.md)

## Exporting the report

The source report is Markdown. DOCX and PDF export were not available in the verified environment because Pandoc, LibreOffice, and a compatible PDF engine were not installed. After installing Pandoc, a DOCX can be generated from the repository root with:

```powershell
pandoc docs/PROJECT_REPORT.md --from=gfm --toc --resource-path=docs -o ContextIQ_Project_Report.docx
```

For PDF, install a Pandoc-supported LaTeX engine such as XeLaTeX, then run:

```powershell
pandoc docs/PROJECT_REPORT.md --from=gfm --toc --resource-path=docs --pdf-engine=xelatex -o ContextIQ_Project_Report.pdf
```

Mermaid `.mmd` diagrams should first be rendered to SVG or PNG with a Mermaid-compatible renderer and the figure references updated for the exported copy. Replace the institution-specific placeholders and obtain required approvals before submission.
