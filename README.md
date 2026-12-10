<div align="center">

# ContextIQ

### Intelligent Research Paper Analysis System

**A local-first NLP research intelligence workspace for scientific PDF analysis, semantic retrieval, evidence review, and cross-paper exploration.**

[![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=white)](https://react.dev/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![SQLite](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white)](https://sqlite.org/)
[![Local inference](https://img.shields.io/badge/Inference-Ollama%20%7C%20CPU-111111)](https://ollama.com/)

**Verified corpus snapshot · 10 research papers · 265 extracted pages · 571 semantic chunks · 270 automated tests passed**

[Overview](#project-overview) · [Features](#implemented-capabilities) · [Architecture](#system-architecture) · [Methodology](#methodology-and-mathematical-foundations) · [Install](#installation-and-running) · [Evaluation](#current-software-test-results) · [Limitations](#10-limitations-and-future-scope) · [Documentation](#documentation-and-references)

</div>

> **Project status (updated 10 December 2026).** Stage 12.9 source changes passed 237 backend tests and 33 frontend tests (270 total); local, showcase, and remote production builds passed; `npm audit` reported zero vulnerabilities; and `pip check` reported no broken requirements. Existing Vite large-chunk warnings remain. The owner reports manually restarting the corrected private backend and confirming that the private workspace works; this is owner confirmation, not an independent post-restart browser acceptance result. Before that restart, a cold browser check recorded throttled resources; extended navigation/stress and live unauthorized-account checks remain incomplete. The private corpus has 10 research papers (265 extracted pages), 10 current remote NLP v2 records, and 571 semantic chunks using 384-dimensional embeddings. Citation mapping does not prove that generated claims are supported. The live Vercel deployment's source commit was not independently verified.

![ContextIQ desktop landing page](docs/screenshots/landing.png)

*Figure 1. Actual local landing page captured in Chrome. The cards inside the 3D hero are decorative illustrations, not live database content or measurements.*

![ContextIQ landing page at a 390-pixel mobile viewport](docs/screenshots/landing-mobile.png)

*Figure 2. Actual mobile landing-page capture. The document width matched the 390 CSS-pixel viewport.*

## Table of contents

- [Project overview](#project-overview)
- [Abstract](#abstract)
- [Project snapshot and scope](#project-snapshot-and-scope)
- [Research corpus](#research-corpus)
- [Implemented capabilities](#implemented-capabilities)
- [Introduction](#1-introduction)
- [Background and related work](#2-background-and-related-work)
- [Requirements](#3-requirements-analysis)
- [System architecture](#4-system-architecture-and-design)
- [NLP methodology](#5-nlp-methodology-and-algorithms)
- [Application modules](#6-system-implementation)
- [Experimental methodology](#7-experimental-methodology)
- [Historical results](#8-historical-results-and-discussion)
- [Stage 12.9 rate limiting and deployment status](#stage-129-rate-limiting-and-deployment-status)
- [Current tests](#current-software-test-results)
- [Mathematical foundations](#methodology-and-mathematical-foundations)
- [PDF ingestion and database](#pdf-ingestion-and-database)
- [Semantic search and RAG](#semantic-search-and-retrieval-augmented-generation)
- [Research intelligence modules](#research-intelligence-modules)
- [Workspace performance](#stage-118-workspace-and-persistence-verification)
- [API reference](#api-reference)
- [Project structure](#project-structure)
- [Technology stack](#technology-stack)
- [Installation](#installation-and-running)
- [Privacy and security](#privacy-and-security)
- [Testing](#current-software-test-results)
- [Academic demonstration](#academic-demonstration)
- [Contributions](#contributions-and-conclusion)
- [Limitations](#10-limitations-and-future-scope)
- [Future scope](#limitations-and-future-scope)
- [Conclusion](#11-conclusion)
- [Documentation index](#documentation-and-references)
- [References](#documentation-and-references)
- [Author and license](#author-and-licensing)
- [GitHub preparation](#github-repository-preparation)

## Project overview

ContextIQ is an academic software project that combines local research-PDF management with traditional NLP, statistical text analysis, transformer-based sentence embeddings, evidence retrieval, and saved corpus-level exploration. It helps a user search, inspect, compare, and navigate a bounded paper collection. The core workflow remains useful when local language-model generation is unavailable: upload, text extraction, NLP, indexing, search, and saved analyses do not depend on successful Ollama inference.

The browser frontend is React with Vite. A Python/FastAPI backend uses SQLAlchemy and SQLite for persistent metadata and analysis records. PDF files and page-level extraction payloads are stored locally. Sentence Transformers and Ollama also run locally after their dependencies and model assets are installed. No paid external AI API is required or configured.

Local operation reduces the need to send research text to a hosted model, but does not provide authentication, operating-system isolation, security certification, or permission to redistribute uploaded PDFs. ContextIQ is intended for local academic exploration, not public multi-user deployment.

### Project links and application modes

- **Repository:** [Bodigestanley/ContextIQ_NLP](https://github.com/Bodigestanley/ContextIQ_NLP). The local `main` HEAD and cached `origin/main` both resolve to `a9cf120`; live GitHub head access was unavailable during this review.
- **Public showcase:** [https://context-iq-nlp.vercel.app](https://context-iq-nlp.vercel.app). It is a static, read-only experience using clearly labeled synthetic examples. It does not connect to the private API or local data.
- **Private demonstration:** authenticated full-stack access through the existing Tailscale private origin, backed by an isolated demonstration database and storage tree on the project owner's computer. The owner reports that the corrected backend was restarted and the workspace is working. That report has not been independently rechecked in a browser after the restart.

The application has three execution modes:

1. **Local full-stack development:** React/Vite frontend, FastAPI, SQLite, local files, NLP/semantic processing, and optional Ollama inference run on the development computer. This is the default developer workflow.
2. **Public read-only showcase:** the Vercel Hobby deployment serves the frontend and synthetic demonstration data only. Upload, analysis, persistence, and live inference are unavailable in this mode.
3. **Private authenticated Tailscale demonstration:** FastAPI serves the same-origin frontend and APIs on the owner's computer, while Tailscale provides private access to authorized users. This mode uses the separate demonstration database and files; it does not expose the owner's local research database.

The private demonstration depends on the host computer, FastAPI, Ollama, and Tailscale remaining running and connected. Its live operation is not provided by Vercel.

## Abstract

Academic literature is growing in scale and technical complexity, making manual discovery of methods, concepts, evidence, and limitations across multiple papers laborious. ContextIQ is a local-first research intelligence prototype that supports these tasks without requiring a paid hosted AI service. It combines PDF organization and page-aware text extraction with scientific text preprocessing, keyword and entity analysis, TF-IDF features, semantic indexing, paper comparison, knowledge discovery, topic and cluster exploration, evidence-linked research-gap candidates, and a retrieval-augmented Assistant.

The frontend uses React and Vite; the Python/FastAPI backend uses SQLAlchemy and SQLite. PyMuPDF extracts selectable text page by page. NLTK, optional spaCy model support, and scikit-learn provide NLP and statistical processing. A pinned `all-MiniLM-L6-v2` Sentence Transformer creates normalized 384-dimensional chunk embeddings. Ollama can run Qwen 2.5 3B locally on CPU. Retrieved passages and database-derived citation metadata are used in the Assistant path. Structural validation can reject malformed output and identifiers that do not map to retrieved evidence, but cannot prove that a generated claim is entailed by a citation.

The local snapshot contains 10 eligible papers, 265 extracted pages, 20 versioned NLP analysis records, and 571 semantic chunks. The separate remote demonstration currently has 10 NLP v2 records; the pinned MiniLM model produces 384-dimensional embeddings. The latest automated suite reports 237 backend and 33 frontend tests passing. Earlier small, provisionally labeled retrieval evaluations reported Hit@5 of 0.6471 for TF-IDF and 0.3529 for MiniLM in the Stage 8 baseline. Later diagnostics identified incomplete and unsupported local-Qwen claims; real-model checks include safe abstentions and validation failures, so reliable fully supported Qwen answers are not established. ContextIQ is therefore a human-in-the-loop exploration tool, not an autonomous reviewer, scientific novelty detector, or source of verified research conclusions.

**Keywords:** natural language processing; scientific literature; information retrieval; TF-IDF; sentence embeddings; semantic search; retrieval-augmented generation; evidence traceability; topic modeling; local AI.

## Project snapshot and scope

The following values describe verified corpus and test snapshots as of 10 December 2026. The database, uploaded PDFs, extracted text, embeddings, and saved runs are runtime data; a source checkout does not contain them. Local and private demonstration NLP-record counts refer to different databases and should not be combined.

| Measure | Verified snapshot |
|---|---:|
| Research papers / pages | 10 / 265 |
| Local NLP analysis records | 20 (versioned records) |
| Current private demonstration NLP v2 records | 10 |
| Current semantic indexes / chunks | 10 / 571 |
| Embedding dimension | 384 |
| Saved paper comparisons | 13 |
| Saved Knowledge / Trends / Research Gap runs | 37 / 37 / 52 |
| Backend / frontend tests | 237 / 33 passed |
| Total automated tests | 270 passed |
| Warm workspace transitions ≤200 ms | 28/30 (93.3%; historical Stage 11.8 run) |
| npm audit (moderate or higher) | 0 vulnerabilities |
| `pip check` / SQLite integrity | clean / `ok` |

These are software and local-state counts, not representative scientific measurements. A saved-run table can include stale, failed, or incomplete records; its row count is not a quality score. No OCR, external scholarly citation graph, cloud vector database, authentication, or automatic novelty verification is implemented.

## Research corpus

The active local corpus contains ten research PDFs under stored categories for AI/ML, cybersecurity, cloud/DevOps, IoT, and blockchain. Pages and stored titles below were checked against the active database and [corpus manifest](docs/RESEARCH_CORPUS_MANIFEST.md). DOI/arXiv routes identify public records; they do not prove the local PDF is an exact publisher version or licensed for redistribution. Authors are omitted because the local records do not provide consistently verified author metadata.

| Stored/extracted title | Pages | Stored label | Public source route / note |
|---|---:|---|---|
| Attention Is All You Need | 15 | AI/ML | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) |
| BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding | 16 | AI/ML | [arXiv:1810.04805](https://arxiv.org/abs/1810.04805) |
| Artificial intelligence and machine learning in cybersecurity: a deep dive into state-of-the-art techniques and future paradigms | 87 | Cybersecurity | [DOI 10.1007/s10115-025-02429-y](https://doi.org/10.1007/s10115-025-02429-y) |
| Dissecting zero trust: research landscape and its implementation in IoT | 28 | Cybersecurity | [DOI 10.1186/s42400-024-00212-0](https://doi.org/10.1186/s42400-024-00212-0) |
| Cloud resource orchestration in the multi-cloud landscape: a systematic review of existing frameworks | 24 | Cloud/DevOps | [DOI 10.1186/s13677-020-00194-7](https://doi.org/10.1186/s13677-020-00194-7) |
| A survey of Kubernetes scheduling algorithms | 26 | Cloud/DevOps | [DOI 10.1186/s13677-023-00471-1](https://doi.org/10.1186/s13677-023-00471-1) |
| A Machine Learning Security Framework for Iot Systems | 12 | IoT | Local file provenance and bibliographic identity were not established; verify with the lawful source before citation. |
| Securing internet of things using machine and deep learning methods: a survey | 25 | IoT | Title/source route in [manifest](docs/RESEARCH_CORPUS_MANIFEST.md); active DB display title is filename-like, so title extraction is not confirmed there. [DOI 10.1007/s10586-024-04509-0](https://doi.org/10.1007/s10586-024-04509-0) |
| A survey on blockchain technology and its security | 15 | Blockchain | [DOI 10.1016/j.bcra.2022.100067](https://doi.org/10.1016/j.bcra.2022.100067) |
| Current trends of blockchain technology: architecture, applications, challenges, and opportunities | 17 | Blockchain | [DOI 10.1007/s43926-024-00058-5](https://doi.org/10.1007/s43926-024-00058-5) |

Stored categories are not independently verified research domains. This is a selected demonstration corpus, not a representative sample of science. PDFs and raw extracted text are deliberately excluded. See the corpus manifest for access and licensing cautions.

## Implemented capabilities

| Module | Implemented behavior | Boundary |
|---|---|---|
| Documents | PDF validation, duplicate detection, local storage, selectable-text extraction with page references, details and deletion. | Scanned-page OCR is not implemented. |
| NLP | Versioned token/sentence summaries, stop words, Porter stems, optional spaCy lemmatization/NER, scientific keywords, section/abstract cues, TF-IDF. | General-language NLP and extraction can be noisy. |
| Semantic Search | Local MiniLM embeddings, page-aware chunks, selected-document filtering and cosine ranking. | Similarity is not confidence, entailment, or truth. |
| Assistant | Intent-aware retrieval, optional local Ollama generation, parsing/validation, citation mapping, abstention and extractive fallback. | Reliable fully supported Qwen answers were not demonstrated in retained final diagnostics. |
| Compare Papers | Saved comparisons, semantic/TF-IDF/keyword similarity, shared/unique terms, per-paper evidence checks. | Similarity is not scientific agreement, quality, plagiarism, or novelty. |
| Knowledge Discovery | Cross-paper term/entity aggregation, evidence links, saved runs and a graph view. | Co-occurrence does not establish causation. |
| Trends | NMF topics, K-Means clusters, PCA view, selected-corpus prevalence and cautious year cues. | Ten papers cannot establish global trends; dates may be uncertain. |
| Research Gaps | Section-aware deterministic candidate extraction and source evidence. | Candidate leads require expert review; novelty is not proven. |
| Overview / Insights | Live API-backed counts and saved-run summaries; sample Insights charts are labeled illustrative. | Samples are not results from uploaded documents. |
| Workspace continuity | Bounded GET cache, selected-paper/run restoration, active-job tracking, shared stale-aware status, local Assistant history. | Saved history is not automatically included in later model prompts. |
## 1. Introduction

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

ContextIQ reduces repetitive document navigation, offers reusable saved analyses, and makes it easier to inspect source passages. The academic baseline uses unauthenticated single-user local mode, which should remain loopback-only. The later private Tailscale demonstration adds identity allow-listing and per-user data partitioning, but is a separate operational demo and has not received an independent security review.

## 2. Background and Related Work

### 2.1 NLP and information retrieval

NLP methods represent, normalize, and analyze human language. Basic tokenization, stop-word filtering, stemming, lemmatization, keyword counts, and named entity recognition provide useful summaries, but their outputs depend on the language model, vocabulary, document quality, and context. TF-IDF remains a transparent lexical baseline: frequent terms in a document receive weight, tempered by how common the terms are across a collection. The foundational information-retrieval treatment by Robertson discusses theoretical arguments for IDF and TF-IDF [9].

### 2.2 Transformer and contextual representations

The Transformer uses self-attention rather than recurrence as its central sequence mechanism [1]. BERT applies bidirectional Transformer encoding and masked language model pretraining [2]. Sentence-BERT adapts pretrained Transformers to produce sentence embeddings useful for cosine-comparable sentence similarity [3]. MiniLM uses self-attention distillation to compress Transformer representations [4]. ContextIQ uses the published `all-MiniLM-L6-v2` sentence-transformers artifact; it does not train or fine-tune that model [5].

Dense semantic retrieval captures some paraphrastic relationships that lexical overlap misses, but similarity is not calibrated relevance, entailment, or evidence support. The Stage 8 comparison on this projectâ€™s provisional judgments found that a simple TF-IDF baseline retrieved judged chunks more reliably at top five than MiniLM. That is a result for the projectâ€™s small annotations and corpus, not a universal result about lexical and dense retrieval.

### 2.3 Topic and cluster analysis

Non-negative matrix factorization approximates a nonnegative term-document matrix as products of lower-rank nonnegative factors; it has been used for parts-based and textual representations [6]. K-Means partitions vectors by minimizing within-cluster squared distance [7]. PCA projects centered data onto orthogonal variance directions [8]. ContextIQ uses these methods as descriptive views of selected documents. They are unsupervised groupings; topic names, cluster membership, and two-dimensional distances do not prove scientific coherence.

### 2.4 Retrieval-augmented generation and rank fusion

RAG supplies retrieved material to a language model at inference time to combine parametric generation with external knowledge [10]. In this application, only a bounded set of selected local passages is supplied to local Qwen; all document/page fields are joined from SQLite. Structural citation validation is useful but cannot prove that a sentence follows from a passage. Stage 8.1 measured reciprocal-rank fusion (RRF), a rank-list combination method [11], but did not deploy it because this experiment did not justify the extra latency.

### 2.5 Methodological references versus evaluation corpus

The papers cited in this chapter explain methods and are listed in `docs/REFERENCES.md`. They are not asserted to be the same set as the applicationâ€™s 10-paper evaluation corpus. The corpus is a local user dataset covering AI/ML, cybersecurity, cloud, IoT, and blockchain. Evaluation labels are provisional and no private document contents are reproduced in this report.

## 3. Requirements Analysis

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

Verified in the current development environment: Windows, Python 3.11.9, Node.js 24.14.0, npm 11.9.0. `package.json` declares React 18, React Router DOM 7.18.7, Vite 6, Axios, Framer Motion, React Three Fiber/Three.js, Lucide React, and Recharts. `backend/requirements.txt` specifies FastAPI, Uvicorn, SQLAlchemy, Pydantic, PyMuPDF, NLTK 3.10.4, spaCy 3.8.18, scikit-learn 1.9.1, NumPy, sentence-transformers 6.3.0, and Torch 2.10.0. Some backend requirements are ranges rather than exact pins; consult the environmentâ€™s installed packages for a strict reproducibility record.

Optional local assets: spaCy `en_core_web_sm` and NLTK `punkt_tab`/English stop-word data; pinned embedding model revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; Ollama model `qwen2.5:3b` for generation. Model downloads are separate setup actions, not automatic service behavior.

### 3.4 Hardware and feasibility

The implementation is designed for CPU execution; GPU is not required. The actual evaluation used CPU inference, but the CPU model, memory capacity, storage capacity, and clock rate were not captured in the saved report, so no precise hardware specification is asserted. PyTorch/Sentence Transformers and Qwen increase memory pressure. The database and local PDF storage avoid a cloud-storage dependency. On a constrained machine, NLP text limits, embedding batch size, selected-paper count, and analysis scope should be reduced. CPU LLM generation may take tens of seconds or more.

### 3.5 Privacy and use cases

The user uploads and organizes papers, runs local analyses, searches passages, asks evidence-bound questions, compares papers, and reviews corpus-level outputs. No account/authentication layer is present. Bind the API and frontend to loopback for personal/local use. Restrict CORS to the intended local origins. Protect `.env`, the SQLite file, PDF storage, extracted text, backups, and model cache. No security certification or multi-tenant isolation is claimed.

## 4. System Architecture and Design

### 4.1 Components

The browser application is a React single-page application built by Vite. React Router maps `/` to the animated landing page and `/app/*` to lazy-loaded workspace pages. Axios calls a shared API client (`src/services/documentsApi.js`) with a default local base URL. FastAPI assembles route modules in `backend/app/main.py`, configures CORS and lifecycle behavior, and exposes `/docs` and `/openapi.json`. SQLAlchemy maps local SQLite entities. PyMuPDF and NLP/semantic services execute in the backend process. Ollama is a separate local inference service.

Diagram source: [01_system_architecture.mmd](docs/diagrams/01_system_architecture.mmd). Render the Mermaid source in a compatible editor to include it as a figure in an exported report.

### 4.2 Data stores and model boundaries

SQLite stores document metadata, full extracted text, versioned NLP outputs, semantic jobs/chunks, and saved comparison/knowledge/trend/gap runs. Original PDF files and page-level extraction JSON are in the configured storage directory (`backend/storage/uploads` and `backend/storage/extracted_text` by default). Embeddings are float32 bytes in SQLite, not an external vector DB. NLTK, spaCy, embedding, and Ollama assets are local runtime dependencies/caches. No cloud API is used by the application.

### 4.3 Processing modes

Upload is an `async` route that streams into a temporary file, validates/extracts, writes file/text artifacts, and commits a document. NLP analysis is a synchronous route computation run in FastAPIâ€™s sync worker context. Semantic indexing, comparison, knowledge, trend, and research-gap run endpoints submit FastAPI `BackgroundTasks` work and return a queued/running record; this is in-process background execution, not a durable external task queue. A process restart can fail/recover queued records; it does not preserve an execution queue. Assistant generation is a synchronous request using local Ollama, with a process-local single-generation lock; the frontend allows a longer request timeout.

### 4.4 Physical data model

The application initializes tables additively with SQLAlchemy `create_all`; this is not a versioned database migration framework. `NLPAnalysis`, `SemanticIndexJob`, and `SemanticChunk` have explicit `documents` foreign keys (and document relationships/cascade handling). Saved comparison and corpus analysis records store selected `document_ids` and source fingerprints as JSON; they do not use per-document relational join tables. The ERD labels this distinction.

## 5. NLP Methodology and Algorithms

The implementation details, equations, pseudocode, variant settings, file locations, and limitations are specified in [NLP Methodology](docs/NLP_METHODOLOGY.md). In brief, it applies Unicode normalization, NLTK token/sentence segmentation with a regex fallback, stop-word filtering, Porter stemming, optional spaCy lemmatization/NER, frequency keywords, scikit-learn TF-IDF, local MiniLM sentence embeddings, cosine ranking, NMF, K-Means, PCA, rule-based concept and gap-candidate extraction, and evidence-bounded RAG. RRF appears only in offline evaluation.

## 6. System Implementation

| Module | Route/UI | Inputs and processing | Outputs / current caveat |
|---|---|---|---|
| Landing page | `/`, `LandingPage.jsx`, `HeroScene.jsx` | Product overview, animated 3D scene and motion. | Navigation into workspace; marketing copy is not evaluation evidence. |
| Research workspace | `/app/*`, `WorkspaceLayout.jsx` | Shared sidebar/layout; lazy route pages. | Navigation and responsive UI. |
| Documents | `/app/documents`, `DocumentsPage.jsx` | Upload/selectable PDF, list, page text, delete. | Local metadata and files; scanned text is not OCRed. |
| NLP | `/app/nlp`, `NLPPage.jsx` | Existing extracted text through NLTK/spaCy/sklearn. | Saved statistics, terms, entities, TF-IDF, abstract; model quality varies. |
| Semantic Search | `/app/search`, `SemanticSearchPage.jsx` | Indexed chunks, local query embedding and cosine ranking. | Page-aware passages; similarity is not confidence. |
| Research Assistant | `/app/assistant`, `AssistantPage.jsx` | Retrieved passages into local Qwen JSON generation. | Validated links/errors/abstention; Stage 8.1 shows incomplete/unsupported outputs. |
| Paper Comparison | `/app/compare`, `ComparePage.jsx` | Select 2â€“5 eligible indexed/NLP-ready papers; saved job with per-paper evidence. | Similarity, shared/unique keywords, model comparison; heuristics do not prove entailment. |
| Knowledge Discovery | `/app/knowledge`, `KnowledgePage.jsx` | Saved NLP entities/keywords and page-aware chunks; optional findings enrichment parameter exists in request. | Corpus concept/entity evidence and bounded graph; co-occurrence is not causality. |
| Research Trends | `/app/trends`, `TrendsPage.jsx` | Selected eligible document texts and existing chunk embeddings. | TF-IDF/NMF topics, K-Means, PCA and weak publication-year cues. |
| Research Gaps | `/app/research-gaps`, `ResearchGapsPage.jsx` | Section-aware rule extraction, compatible saved knowledge/trends and evidence. | Ranked candidates only; local LLM refinement is explicitly disabled by endpoint. |
| Research Insights | `/app/insights`, `InsightsPage.jsx` | Existing illustrative/sample data. | Clearly labeled example charts; not derived from corpus. |
| Dashboard | `/app`, `OverviewPage.jsx` | Read-only API snapshot of current DB/saved compatible runs. | Counts, NLP/index states, comparison/knowledge/trend/gap summaries. |
| Settings | `/app/settings`, `SettingsPage.jsx` | Local status/config display. | No account or cloud controls. |

Source of truth for routes and request/response fields: [API Documentation](docs/API_DOCUMENTATION.md) and backend OpenAPI at `/openapi.json`.

## 7. Experimental Methodology

The Stage 8 corpus consists of 10 eligible research papers spanning several stored categories, with 265 pages and 571 research chunks. The SQLite library has 11 documents total and 573 semantic chunks; one stored CV is preserved but excluded from paper analytics. The saved corpus includes papers on AI/ML, cybersecurity, cloud, IoT, and blockchain. No private CV text or source PDF contents are reproduced.

The Stage 8 retrieval file contains 20 queries (17 provisionally answerable and 3 unsupported) with incomplete, agent-created relevant chunk IDs; the independent-human review flag is unresolved. The six-question RAG subset has four answerable and two intentionally unsupported prompts. Stage 8.1 added a frozen five-question set (three answerable/two unsupported), with provisional reference answers/chunks. Its annotations were not independently reviewed. The retrieval evaluation used TF-IDF, stored MiniLM vectors with the pinned local model, and an offline RRF experiment; the actual Assistant tests used live local Qwen through the API. Regression tests are software tests and are not the evaluation relevance labels.

Metrics and experimental configs are defined in [Testing and Evaluation](docs/TESTING_AND_EVALUATION.md). Saved official Stage 8 numbers and separately measured Stage 8.1 diagnostic numbers are reported separately; different candidate depths, query sets, and implementations must not be combined into a single score.

## 8. Historical Results and Discussion

### 8.1 Stage 8 retrieval baseline

The official saved Stage 8 artifact reports 17 answerable provisional queries. At top five, TF-IDF obtained Precision 0.1294, Recall 0.5882, Hit Rate 0.6471, reciprocal rank 0.3912; MiniLM obtained 0.0706, 0.3529, 0.3529, and 0.1931. Median warm ranking time, excluding query-vector generation and startup, was 6.12 ms and 0.075 ms respectively. The Stage 8 batch query embedding took 7,405.56 ms for the evaluation set. These are exploratory scores under incomplete labels; unjudged chunks are not known negatives.

### 8.2 Stage 8.1 matched retrieval experiment

The separate Stage 8.1 diagnostic evaluated the same 20 Stage 8 questions with top 1/3/5 metrics and MRR over a candidate list up to depth 100. TF-IDF/MiniLM/RRF P@5 were 0.1294/0.0706/0.0824; R@5 0.5882/0.3529/0.4118; Hit@5 0.6471/0.3529/0.4118; MRR 0.4245/0.2418/0.3640. Median latencies were 4.86/15.16/19.87 ms, including query embedding where applicable. The five-question frozen set had P@5 0.1333 for all methods, Recall@5 0.6667 for all methods, and Hit@5 0.6667 for all; top-rank and MRR values varied. Its tiny sample is unsuitable for method selection. RRF was not adopted because it did not justify added latency on the main diagnostic set. The chart and full @1/@3/@5 table are in [Stage 8.1 report](evaluation/STAGE8_1_IMPROVEMENT_REPORT.md).

### 8.3 RAG outcomes by configuration

| Run | Answerable questions with source-reviewed correct answers | Unsupported prompts | Interpretation |
|---|---:|---:|---|
| Original Stage 8 six-request baseline | 0/4 | 2/2 abstained | All six returned the explicit insufficient-evidence state; no citations. |
| Stage 8.1 six-request diagnostic after retrieval/prompt changes | 2/4 | One output validation error; one unsafe source-label claim was initially accepted | R02 and R03 were supported; R01 was incomplete; R04 included an unsupported extra claim. The later R06 guard check rejected the source-label-as-grant claim with HTTP 502. |

The final guard configuration was **not** retested across all six requests. The targeted R06 repeat is reported separately and must not be combined as though it were a complete final-configuration dataset. Structural source ID/page mapping succeeded for the citations that were returned, but R01 and R04 illustrate why such mapping is not semantic validation. R05 closed with an output-validation error, not a successful answer. The R06 reproduction confirmed an unsafe accepted output before the fix; the follow-up request after the guard returned HTTP 502 and no answer. Stage 8.1 generation times ranged roughly 50â€“68 seconds for responses with recorded generation times, except for the R01 cold embedding-model initialization in the retrieval interval.

### 8.4 Research intelligence and dashboard

The reviewed saved corpus runs report five NMF topics, four K-Means clusters, silhouette 0.57022, 10/10 dominant-topic coverage, 100 normalized concepts (97 shared and 3 unique within the selected corpus), 1,753 entities detected (400 returned), 2,482 evidence records, 111 graph nodes, 250 edges, and 12 research-gap candidates. Topic diversity was reported as 1.0 and mean top-term Jaccard overlap as 0.0. These are computed properties of saved runs, not ground-truth quality measures. All 12 inspected gap evidence references resolved, but one candidate had a truncation/fragment flag. The historical comparison containing a claim that both Attention and BERT used GLUE remains flagged as unsupported; it has not been rewritten.

Five warm read-only API samples in the Stage 8 benchmark measured dashboard overview median 560.43 ms (mean 512.61 ms), Semantic Search 29.57 ms, saved knowledge 154.71 ms, saved trends 67.75 ms, saved gaps 80.34 ms, and saved comparison 4.27 ms. These local warm samples are not a load test.

## 9. Earlier Testing and Verification

The backend has unit/service tests and API integration tests using temporary databases and files; the suite covers document upload/extraction, NLP capability states, semantic indexing/retrieval, Assistant parsing/validation, and saved intelligence run behavior. A Stage 8.1 regression test covers citation-label-as-factual-content rejection and comparison evidence attribution. At the historical Stage 8.1 checkpoint, 145 backend tests passed, the production Vite build passed, npm audit found zero vulnerabilities, and Python dependencies were consistent. Those earlier counts are retained as historical results; current suite totals are reported in [Current software test results](#current-software-test-results). Build output included the existing `HeroScene` and `BarChart` bundle-size warnings.

Stage 7.6 previously performed a headless Chrome browser workflow: the saved report states that 12 routes loaded, key navigation was exercised, and no browser exceptions/network failures were recorded; it also used an isolated temporary DB for upload/NLP/index/delete. This is historical Stage 7.6 verification, not a current Stage 9 browser test. Stage 8.1 tested HTTP SPA paths and APIs but lacked browser-control runtime, so visual rendering and console behavior were not verified then. The five-passed regression suite does not establish perfect NLP accuracy.

## 10. Limitations and Future Scope

The research corpus is small. Labels are provisional and incomplete. General English NER and tokenization can misclassify scientific acronyms and terms; PDF extraction can lose layout and scanned-page text; uploaded metadata is sparse. Dense similarity can rank an adjacent but non-answering passage. The Assistantâ€™s 3B local model may abstain, under-answer, include unsupported material, or misuse reserved citation labels. Citation-ID/document/page checks and heuristic guards do not prove entailment. Research-gap candidates are source/corpus observations, not proven novelty outside the selected corpus. NMF/K-Means results are descriptive; detected years can be weak cues rather than verified publication dates. CPU generation is slow. Frontend hero/chart bundles exceed the Vite warning threshold. Authentication is absent, and exposure beyond loopback is inappropriate.

Future work may evaluate larger independent human-labeled corpora, domain-specific NER/embeddings, OCR/layout extraction, claim-level evidence checking, improved retrieval/reranking, more capable local inference on suitable hardware, expert review, authentication, and scalable indexing. These are proposals, not implemented features. Details are in [Limitations and Future Scope](docs/LIMITATIONS_AND_FUTURE_SCOPE.md).

## 11. Conclusion

ContextIQ implements a local end-to-end research document workflow: PDF persistence and selectable extraction, NLP feature calculation, page-aware sentence embedding search, local RAG, saved comparisons, concept/evidence graphs, NMF topics, embedding clusters, and rule-based gap candidates. It also provides dashboard summaries and source links that support human inspection. Its local design is useful for a bounded corpus and avoids paid inference APIs.

Evaluation shows the practical limits of small, unreviewed labels and local generation. TF-IDF outperformed MiniLM at top five on the provisional Stage 8 set. The RRF alternative did not justify deployment. Stage 8.1 produced two source-reviewed answers out of four provisionally answerable questions, while revealing incomplete and unsupported claims and a citation-label failure. A targeted guard blocked the reproduced label misuse, but the full six-question set was not rerun on that final guard configuration. ContextIQ therefore supports assisted research exploration, not autonomous literature review, verified novelty claims, or unrestricted production use.

## Stage 11.8 workspace and persistence verification

Stage 11.8 focused on integration and stability. The frontend request cache is bounded to 128 entries, deduplicates concurrent requests, reuses recent results for short configured TTL windows, and can serve the last good value while refreshing. Failed refreshes preserve the visible data and surface a notice. Invalidation is scoped to affected data. Active analysis polling remains live; large text, PDF, embedding, and inference responses are not treated as general cached lists.

Workspace selections, filters, and saved-run identifiers are restored from lightweight browser preferences. Large source text, embeddings, and graphs remain in the backend. Active job IDs survive route changes so a page can reconnect instead of submitting a duplicate job. Header, sidebar and Assistant share stale-aware service status.

Assistant conversations and messages persist in additive SQLite tables. The API supports listing, search, pagination, creation, detail retrieval, rename, and deletion. Saved answers preserve citations and can be restored after backend restart without another inference call. Startup marks abandoned in-progress messages interrupted. This is persistence, not conversational memory: later prompts do not automatically include previous exchanges.

Browser checks exercised state restoration, an active Knowledge job across navigation, Assistant restore after backend restart, chat rename/search/delete, and service status during a backend outage. A restored answer was an exact extractive fallback with a database-resolved source/page, not Qwen output. Temporary test chats and a temporary acceptance run were removed afterward.

### Navigation and backend timing

Twenty-eight of 30 warm feature-route transitions met the 200 ms threshold (93.3%; median 128 ms, mean 152 ms). These repeated transitions reuse already-loaded data; they do not measure clean startup or every API. Initial feature arrivals measured 597–870 ms. In a later API sample while 20 browser contexts polled status, saved-history medians were 651 ms for Knowledge, 574 ms for Trends, and 522 ms for Research Gaps; the dashboard median was 3.66 seconds. That CPU-contended sample is not directly comparable with the baseline and did not demonstrate the dashboard target. Vite still warns about the 824.93 kB HeroScene and 443.37 kB BarChart chunks before gzip.

## Current software test results

| Check | Latest verified result |
|---|---|
| Backend tests | 237 passed, 0 failed |
| Frontend tests (`npm run test:frontend`) | 33 passed, 0 failed |
| Total automated tests | 270 passed |
| `npm run build`, `npm run build:showcase`, `npm run build:remote` | Passed; large-chunk warnings remain |
| `npm audit --audit-level=moderate` | 0 vulnerabilities |
| Python `pip check` | No broken requirements |
| SQLite `PRAGMA integrity_check` | `ok` |
| Browser routes | An earlier browser check loaded all 11 workspace route headings. Before the owner's reported corrected-backend restart, a cold private-workspace browser check observed 12 HTTP 429 responses among 30 resources, including JS chunks and Assistant status. No independent browser acceptance run was performed after restart. |
| Mobile layout | Earlier 390 px checks are historical; a post-restart route-by-route mobile pass was not completed. |

These are local checks, not a CI badge or a correctness guarantee across operating systems, hardware, or arbitrary PDFs. Test coverage percentage was not measured. See the sanitized [Stage 11.8 metrics](evaluation/sanitized_stage11_8_metrics.json).

## Methodology and mathematical foundations

ContextIQ integrates established algorithms; it does not claim to invent them. Full parameter and source notes are in [NLP Methodology](docs/NLP_METHODOLOGY.md). Equations below summarize the implemented method families.

### Term frequency and TF-IDF

For term `t` in document `d`, normalized term frequency is:

$$
\operatorname{tf}(t,d)=\frac{f(t,d)}{\sum_{t'}f(t',d)}
$$

With scikit-learn smoothed inverse document frequency for `N` documents and `df(t)` documents containing `t`:

$$
\operatorname{idf}(t)=\log\left(\frac{1+N}{1+\operatorname{df}(t)}\right)+1,\qquad w(t,d)=\operatorname{tf}(t,d)\operatorname{idf}(t)
$$

The vectorizer L2-normalizes rows. The NLP view fits one document, so it has no cross-document rarity signal and behaves as a normalized within-document term ranking. Paper comparison fits selected-corpus unigram/bigram TF-IDF after English stop-word removal. Assistant lexical scoring has its own representation over retrieved passages; these are not one global term index.

### Cosine similarity and Jaccard

For vectors `x` and `y`:

$$
\operatorname{cos}(x,y)=\frac{x\cdot y}{\lVert x\rVert_2\lVert y\rVert_2}
$$

Stored MiniLM vectors are normalized float32 values and have 384 dimensions. For keyword sets `A` and `B`:

$$
J(A,B)=\frac{|A\cap B|}{|A\cup B|}
$$

These scores describe representation overlap. They are not probabilities, confidence, entailment, truth, quality, plagiarism, or novelty.

### NMF, K-Means, PCA and attention

Non-negative Matrix Factorization approximates a non-negative document-term matrix:

$$
V\approx WH,\qquad W\geq0,\ H\geq0
$$

K-Means minimizes within-cluster squared distance:

$$
\min_{C_1,\ldots,C_k}\sum_{j=1}^{k}\sum_{x_i\in C_j}\lVert x_i-\mu_j\rVert_2^2
$$

PCA projects centered vectors along high-variance directions for display; the two-dimensional view does not preserve all original-space distances. Scaled dot-product attention is:

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

The attention equation describes the pretrained Transformer family, not a model trained by ContextIQ. MiniLM and Qwen weights remain pretrained third-party assets.

## PDF ingestion and database

```mermaid
flowchart TD
  U[Select PDF] --> V[Validate type, size and readability]
  V -->|Invalid or duplicate| E[Return error; preserve stored data]
  V -->|Valid| S[Write PDF to local storage]
  S --> X[PyMuPDF extracts selectable text by page]
  X --> D[Persist document metadata and page text]
  D --> N[Run versioned NLP when requested]
  D --> C[Create bounded page-aware sentence chunks]
  C --> M[Load pinned MiniLM model on CPU]
  M --> I[Persist normalized float32 vectors and pages]
  N --> A[Expose analysis and capability warnings]
  I --> R[Search or selected-corpus analysis]
  R --> P[Save results with source scope/fingerprint]
  P --> UI[Render results and evidence references]
```

Upload does not silently run NLP or semantic indexing; those are separate operations. Scanned pages without selectable text are reported rather than passed through an OCR engine. Page references support inspection of retrieved evidence. Runs can be queued, running, completed, completed with warnings, failed, stale, or interrupted. FastAPI background jobs run in-process and are not a durable external queue.

## System architecture

```mermaid
flowchart LR
  User --> Web[React and Vite SPA]
  Web --> State[Workspace state and shared service status]
  Web --> Cache[Bounded request cache and API client]
  Cache --> API[FastAPI routes and schemas]
  API --> PDF[Document and PDF services]
  API --> NLP[Scientific NLP]
  API --> Retrieval[Chunking, embedding and retrieval]
  API --> Intel[Comparison, knowledge, trends, gaps, dashboard]
  Retrieval --> Ollama[Optional loopback Ollama / Qwen]
  API --> Chats[Conversation persistence]
  PDF --> DB[(SQLite)]
  NLP --> DB
  Retrieval --> DB
  Intel --> DB
  Chats --> DB
  PDF --> Files[(Local PDF and page-text files)]
  Intel --> Views[Evidence and analytics UI]
```

Presentation is React; API/application logic is FastAPI; scientific NLP and semantic retrieval are separate local services; optional Ollama generation is bounded by retrieved passages; SQLite and local files persist user data. Deterministic NLP/search and saved results remain useful if Ollama is missing or rejects a response.

## Assistant evidence workflow

```mermaid
sequenceDiagram
  participant R as Researcher
  participant F as React Assistant
  participant A as FastAPI
  participant S as Retrieval
  participant D as SQLite
  participant O as Local Ollama
  R->>F: Submit scoped question
  F->>A: POST /api/assistant/chat
  A->>S: Resolve scope, embed and rank candidates
  S->>D: Load current chunks and section metadata
  S-->>A: Deduplicated passages and source identifiers
  alt Insufficient evidence
    A-->>F: Abstention or evidence-only response
  else Generation attempt
    A->>O: Bounded local JSON generation request
    O-->>A: Model output
    A->>A: Parse and validate citation identifiers
    A->>D: Resolve source title and page from retrieved chunks
    A-->>F: Answer, safe error, or extractive fallback
  end
```

Semantic/lexical ranking plus section preferences are used in the real Assistant; offline reciprocal-rank fusion was not deployed. Structural citation mapping does not prove claim entailment. The backend constructs citation metadata from retrieved chunks rather than trusting model-supplied document/page fields.

## Semantic search and retrieval-augmented generation

Semantic search embeds a query with the same pinned model used for the indexed chunks. The backend filters to current selected indexes, ranks normalized vectors by cosine similarity, applies the configured threshold, and returns bounded passages with document/page metadata. Page-aware sentence splitting uses an approximately 450-token target with 75-token overlap by default; long content is windowed to the embedding model's supported token limit. Similarity scores rank candidates rather than provide calibrated relevance or confidence.

The Assistant adds lexical evidence, intent-sensitive section preference, duplicate filtering, and evidence-sufficiency checks. With no qualifying evidence it can abstain without calling Qwen. When Ollama generation is attempted, output parsing and citation checks reject malformed output and fabricated identifiers; page/document metadata is resolved from retrieved database chunks. Citation existence does not establish claim entailment. Extractive fallback is labeled separately from Qwen generation. The latest retained diagnostics do not demonstrate reliable fully supported Qwen answers.

## Research intelligence modules

**Paper comparison** selects two to five eligible papers and saves an asynchronous result containing TF-IDF and embedding cosine values, keyword Jaccard, shared/unique terms and paper-specific evidence checks. A Stage 11.7 stop-word correction changed one cross-domain TF-IDF example from 0.6438 to 0.0701; its embedding cosine was 0.0664 and keyword Jaccard 0.0. These numbers describe one comparison, not agreement or novelty.

**Knowledge Discovery** aggregates normalized concepts/entities with page-linked evidence; graph edges describe observed co-occurrence, not causation. **Research Trends** applies selected-corpus TF-IDF, NMF, K-Means and PCA, and labels year cues as uncertain where needed. **Research-gap candidates** use deterministic section-aware limitations/future-work/challenge cues; candidate scores are heuristics and optional LLM refinement is disabled. None of these 10-paper outputs establishes global trends or research novelty. Overview uses backend counts; Insights sample charts are not presented as results from uploaded documents.

## Database architecture

```mermaid
erDiagram
  DOCUMENTS ||--o{ NLP_ANALYSES : has
  DOCUMENTS ||--o| SEMANTIC_INDEX_JOBS : indexed_by
  DOCUMENTS ||--o{ SEMANTIC_CHUNKS : split_into
  PAPER_COMPARISONS }o..o{ DOCUMENTS : "selected IDs in JSON"
  KNOWLEDGE_RUNS }o..o{ DOCUMENTS : "selected IDs in JSON"
  TREND_RUNS }o..o{ DOCUMENTS : "selected IDs in JSON"
  RESEARCH_GAP_RUNS }o..o{ DOCUMENTS : "selected IDs in JSON"
  ASSISTANT_CONVERSATIONS ||--o{ ASSISTANT_MESSAGES : contains
```

Documents have explicit foreign-key relationships to NLP rows, index jobs and chunks. Analysis run scopes are stored as JSON identifiers, not join-table constraints. Conversation messages preserve status and citation metadata. An additive `schema_migrations` marker supports the Stage 11.8 initialization; the application does not use a general Alembic migration system. More details are in [Database Design](docs/DATABASE_DESIGN.md).

## API reference

The authoritative live schema is `/openapi.json`; Swagger UI is `http://127.0.0.1:8000/docs` after startup. The frontend client is `src/services/documentsApi.js`. See [API Documentation](docs/API_DOCUMENTATION.md) for parameters and response models.

| Area | Representative endpoints |
|---|---|
| Health/dashboard | `GET /api/health`; `GET /api/dashboard/overview` |
| Documents | `POST /api/documents/upload`; list/stats/detail/text/delete under `/api/documents` |
| NLP | `POST /api/nlp/documents/{document_id}/analyze`; saved analysis, keywords, entities, statistics and abstract; `POST /api/nlp/corpus/tfidf` |
| Semantic | Model status, index/reindex/job status/chunks, and `POST /api/semantic/search` under `/api/semantic` |
| Assistant | `GET /api/assistant/status`, `/models`, `/health`; `POST /api/assistant/chat` |
| Recent chats | `GET/POST /api/assistant/conversations`; `GET/PATCH/DELETE /api/assistant/conversations/{conversation_id}` |
| Comparison | Candidates and saved comparison create/list/detail/delete under `/api/comparisons` |
| Knowledge | Candidates, extract, saved run and graph endpoints under `/api/knowledge` |
| Trends | Candidates, analyze and saved run endpoints under `/api/trends` |
| Research gaps | Candidates, analyze and saved run endpoints under `/api/research-gaps` |

## Project structure

```text
ContextIQ/
├── README.md, index.html, package.json, package-lock.json, vite.config.js
├── src/ (components, data, pages, services, styles)
├── tests/frontend/ (Node frontend tests)
├── backend/
│   ├── app/ (api, core, database, models, schemas, services)
│   ├── tests/ (backend unit, service and API tests)
│   ├── scripts/ and requirements.txt
├── docs/ (academic and technical guides, diagrams, screenshots)
├── evaluation/ (historical reports and sanitized aggregates)
└── scripts/ (setup, startup, shutdown, backup and packaging)
```

The tree excludes dependencies, build output, virtual environments, model caches, databases, uploads, extracted text, temporary files, and submission archives.

## Technology stack

| Technology | Declared or observed version | Role |
|---|---|---|
| React / React DOM | `^18.3.1`; installed 18.3.1 | Frontend |
| React Router DOM | `^7.18.7`; lock 7.18.7 | Routing |
| Vite / React plugin | `^6.0.7` / `^4.3.4`; lock 6.4.6 / 4.7.0 | Build and dev server |
| Axios | `^1.22.0`; lock 1.22.0 | API client |
| Framer Motion | `^11.15.0` | Animation |
| React Three Fiber / Three.js | `^8.17.10` / `^0.171.0`; lock 8.18.0 / 0.171.0 | 3D landing hero |
| Recharts / Lucide | `^3.11.3` / `^0.468.0`; lock 3.11.3 / 0.468.0 | Charts and icons |
| Python | 3.11.9 observed | Backend runtime |
| FastAPI / Uvicorn | Declared `>=0.115,<1.0` / `>=0.30,<1.0`; installed 0.165.2 / 0.55.0 | API server |
| SQLAlchemy / Pydantic | Declared `>=2.0,<3.0` / `>=2.8,<3.0`; installed 2.1.10 / 2.14.4 | ORM and validation |
| PyMuPDF | `>=1.24,<2.0`; installed 1.28.2 | PDF extraction |
| NLTK / spaCy | 3.10.4 / 3.8.18 | NLP processing |
| scikit-learn / NumPy | 1.9.1 / installed 2.4.6 | Statistical methods |
| Sentence Transformers / PyTorch | 6.3.0 / 2.10.0 CPU | Local embeddings |
| SQLite | System library | Persistent relational store |
| Ollama / Qwen | `qwen2.5:3b`; runtime install-specific | Optional local inference |
| Node.js / npm | 24.14.0 / 11.9.0 observed | Frontend tooling |

Manifest constraints and lockfile resolutions are authoritative: [package.json](package.json), [package-lock.json](package-lock.json), and [backend/requirements.txt](backend/requirements.txt). Optional NLP resources and model weights are separate from Python packages.

## Installation and running

The verified setup is Windows with Python 3.11, Node 24, and npm 11. Other operating systems are unverified adaptations. First-time dependencies and model weights may require internet. The source repo has no active corpus, database, extracted pages, or pretrained model weights.

After a GitHub destination is approved, substitute its real URL:

```powershell
git clone <repository-url> ContextIQ
Set-Location ContextIQ
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_contextiq.ps1
```

For optional local generation, install Ollama and separately prepare the model:

```powershell
ollama pull qwen2.5:3b
ollama serve
```

Start from the project root with `.\START_CONTEXTIQ.bat`; stop launcher-owned services with `.\STOP_CONTEXTIQ.bat`. Default URLs are frontend `http://127.0.0.1:5173/`, workspace `/app`, health `http://127.0.0.1:8000/api/health`, and Swagger `http://127.0.0.1:8000/docs`. The launcher does not download Qwen automatically. See [Installation Guide](docs/INSTALLATION_GUIDE.md) for manual startup and troubleshooting.

### Static public showcase deployment

**Local mode** remains the default and uses `VITE_API_BASE_URL` or `http://127.0.0.1:8000`. **Showcase mode** is static and read-only, uses synthetic examples only, and never connects to localhost, FastAPI, SQLite, Ollama, or mutation endpoints. Assistant responses are scripted, not generated. No backend environment variable is needed for the public build.

Run and preview the showcase build locally:

```powershell
npm ci
npm run build:showcase
npm run preview
```

[`vercel.json`](vercel.json) sets Vite, root `.`, install `npm ci`, build `npm run build:showcase`, output `dist`, and an SPA fallback for direct `/app` route loads. Configure **no environment variables** on Vercel; keep `VITE_API_BASE_URL` local-only.

The public showcase is deployed at [context-iq-nlp.vercel.app](https://context-iq-nlp.vercel.app). Vercel Hobby is currently $0 for personal, non-commercial use. It has usage limits; Hobby deployments pause at included usage rather than adding pay-as-you-go charges. Check its [terms](https://vercel.com/docs/plans/hobby) and [limits](https://vercel.com/docs/limits). Vercel hosts only the frontend, never FastAPI, SQLite, PDFs, embeddings, or Ollama.

**Private demonstration mode uses a separate database and storage tree.** FastAPI serves its same-origin frontend and API through the already configured private Tailscale identity proxy. The backend accepts only the configured exact HTTPS `.ts.net` host and allow-listed identity; the public Vercel showcase remains separate. Stage 12.6 adds an explicit, idempotent corpus importer that calls the existing upload, NLP, and semantic-index APIs. It checks isolation and the original database hash before and after import. Do not copy the original database or private workspace data into the demonstration store.

The next normal local backend startup will add an `owner_id` column to the existing SQLite tables with the value `local` for existing rows. This migration is additive: it does not copy, delete, or rewrite PDF, NLP, embedding, or conversation payloads. A temporary legacy-schema test confirms existing row values survive this migration. The original database was not migrated during this preparation.

## Stage 12.9 rate limiting and deployment status

Stage 12.9 adds endpoint-aware remote rate limiting with separate quotas for authenticated static/SPA requests, status reads, ordinary API reads, writes, uploads, and CPU-intensive jobs. Authenticated static files no longer consume the ordinary API quota. HTTP 429 responses include `Retry-After`; frontend errors explain the wait without presenting rate limiting as backend unavailability. Status and active-job polling is reduced or paused in hidden tabs, and semantic index polling uses a slower interval. Expensive writes and inference requests are not automatically repeated. Host/identity authentication and per-user demonstration-database isolation remain in place.

The owner reports successfully restarting the corrected private backend after the Stage 12.9 changes and confirms that the private workspace is working. This is manual owner confirmation, not an independent post-restart browser acceptance result. Before that restart, a cold browser check observed 12 HTTP 429 responses among 30 resources. Extended navigation/stress testing and live unauthorized-account verification remain incomplete.

The local `main` HEAD and cached `origin/main` both resolve to `a9cf120`, the commit supplied for this review. A live GitHub query could not be authenticated in this environment. The Vercel production URL is documented above, but its deployed commit SHA could not be independently verified because Vercel deployment metadata was unavailable. Do not infer deployment commit linkage from the URL alone.

### Private remote demonstration

This private demonstration runs on the host computer for a **personal, non-commercial** demonstration. The host computer, FastAPI, Ollama, and Tailscale must remain running and connected. Performance is bounded by that laptop's CPU and network. Vercel continues to host only the public, read-only showcase; private requests do not go through Vercel.

The prepared design uses Tailscale Serve to provide a private HTTPS origin to tailnet users and forward traffic to FastAPI on `127.0.0.1:8000`. The backend trusts only exact `Tailscale-User-Login` identities and a manually configured exact `.ts.net` hostname. Tailscale documents that Serve removes client-supplied identity headers and recommends keeping the proxied service bound to localhost. Serve is private to the tailnet; **Funnel is not used**. Keep the tailnet ACL limited to the intended users and devices. Tailscale Personal currently lists $0 pricing for up to six users and three ACL groups, for non-commercial use. Avoid its paid-feature trial and do not enter billing details. Plan terms can change; confirm the current [pricing](https://tailscale.com/pricing) before use. [Serve CLI](https://tailscale.com/docs/reference/tailscale-cli/serve), [identity headers](https://tailscale.com/docs/features/tailscale-serve), [Funnel](https://tailscale.com/docs/features/tailscale-funnel).

The private API was reachable over the configured private HTTPS origin during Stage 12.6 verification. No Tailscale Serve, Funnel, ACL, or sharing configuration was changed. The private demo store contains ten papers, 265 pages, ten NLP v2 analyses (`completed_with_warnings`), and 571 indexed chunks. A repeat importer dry run found all ten PDF hashes already represented and performed no writes. A labeled two-message test conversation remained readable after a controlled FastAPI restart; the same private proxy then returned healthy status and all ten documents.

The corpus import tool is `scripts/import_remote_corpus.py`. From the project root, run `backend/.venv/Scripts/python.exe scripts/import_remote_corpus.py --dry-run` to inspect the ten local corpus PDFs without writes; `--execute` opts into sequential API ingestion and metadata synchronization. It refuses to run unless remote mode, the isolated database, one allow-listed identity, API/database record agreement, and the protected local-database fingerprint are verified. It preserves duplicate hashes and follows the backend upload rate limit; a rate-limited run can be safely resumed.

1. Build the same-origin frontend from the project root:

   ```powershell
   npm ci
   npm run build:remote
   ```

2. Keep `backend/.env` outside Git and do not print or share it. Remote mode is enabled only for the configured allow-listed identity and host. The remote database is fixed to `backend/remote_demo/storage/contextiq_remote.db`; remote files are stored below that isolated directory in per-user folders. Never copy the local `storage` directory or PDFs into it.

   ```powershell
   if (-not (Test-Path .\backend\.env)) { Copy-Item .\backend\.env.example .\backend\.env }
   notepad .\backend\.env
   ```

3. In PowerShell, launch only on loopback:

   ```powershell
   Set-Location .\backend
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

   The remote process must bind only to loopback. Do not bind Uvicorn to `0.0.0.0` or the laptop's LAN address. In the current Stage 12.6 workspace the separately scoped database already contains demonstration data; check the active mode before running another server.

4. No Tailscale Serve, Funnel, ACL, device-sharing, or public-access configuration was changed for Stage 12.6. The authenticated private HTTPS API was reachable for verification through the pre-existing proxy. Any change to tailnet sharing requires a separate explicit decision; never run `tailscale funnel` for this application.

Remote users can upload selectable-text PDFs (up to the configured 25 MB limit), run NLP/indexing/search, use the Assistant, compare papers, and create knowledge/trend/gap analyses inside their own demonstration partition. SQLite records and files persist on this laptop. Per-user rate limits and an upload limit are applied. The laptop must remain available; there is no hosted backend uptime, backup, OCR, or guaranteed generation quality. Keep the allowlist short and revoke access promptly when no longer needed.

The remote HTTP guard authenticates the exact host and tailnet identity before serving either API responses or SPA files. It separates authenticated static/SPA requests (300/minute), status reads (120/minute), normal API reads (90/minute by default), writes (30/minute), uploads (5/hour), and CPU-heavy jobs (4/minute); the API-read default is configurable with `CONTEXTIQ_REMOTE_MAX_REQUESTS_PER_MINUTE`. Static files do not consume the API concurrency gate. API concurrency remains capped at four, and 429 responses include `Retry-After`. These are conservative application-level process limits, not a distributed limiter; they reset on restart and are intended for this single-host private demo. Status and active-job polling pauses while tabs are hidden, and semantic index polling backs off to five seconds (15 seconds while hidden). No expensive write or inference request is automatically retried.

Stage 12.9 verification: the backend suite passed 237/237, frontend tests passed 33/33, local/showcase/remote builds completed, `npm audit` found zero vulnerabilities, and `pip check` found no broken requirements. Before the owner-reported restart, a cold private-workspace browser load returned 30 observed resource responses, including 12 HTTP 429 responses affecting JavaScript chunks and Assistant status. The source-level limiter fix passed isolated security tests. The owner later reported manually restarting the corrected backend and confirmed the workspace works; that report is not independent browser acceptance. Extended desktop/mobile navigation and stress testing, and live unauthorized-account verification, remain incomplete.

Earlier checks exercised the private API and identity flow through the configured private HTTPS origin. They do not establish tailnet membership, ACL policy, availability outside the tested client, or safe exposure to additional users. No public tunnel was created. Automated tests cover app-level allowlisting, account data partitioning, cross-origin write rejection, body limits, and fail-closed wildcard configuration; live unauthorized-account verification remains incomplete. In six exact Assistant cases, two answers were generated with validated citations, one used a validated extractive fallback, two abstained, and one returned a validation failure; this small set does not establish reliable generative accuracy.

## Privacy and security

The local workflow stores PDFs, extracted page text, analysis, chats, and models on the user's machine. Local development mode is single-user and unauthenticated; private demonstration mode applies an allow-list and per-user data partitioning but has not received an independent production security review. The launcher binds to loopback and the server constrains Ollama to loopback. Input validation and resource limits address common paths, but extended deployment stress testing and live unauthorized-account verification remain incomplete. Do not expose the local development server to a shared/public network. Local execution does not guarantee host security or a right to redistribute uploaded papers.

The ignore rules exclude secrets, local databases, PDFs, extracted text, embeddings, model caches, raw traces, logs, backups, and ZIPs. Sanitized metrics and safe landing screenshots remain. Ignore rules cannot remove files from Git history.

## Academic demonstration

1. Open the landing page and `/app`; note that source checkouts contain no private PDFs.
2. Review NLP warnings and page-linked search results; similarity is not confidence.
3. Demonstrate saved comparison, Knowledge, Trends, and gap-candidate views as corpus-specific exploratory outputs.
4. Distinguish API-backed local Overview counts from illustrative Insights charts. Explain that Assistant outputs require evidence review and the latest retained diagnostics do not establish reliable Qwen answers.

## Contributions and conclusion

ContextIQ integrates PDF intake, NLP, retrieval, local inference, and cross-paper exploration. It supports evidence inspection but does not automate scientific judgment or claim new NLP algorithms. Deterministic analysis remains available when local inference is unavailable or rejected.

## Limitations and future scope

The corpus is small and selected, labels are provisional, PDF layout and bibliographic extraction can be inaccurate, and NLP extraction may report warnings or miss information. Entity recognition is noisy, retrieval can miss evidence, and citation mapping is not semantic entailment. Qwen CPU generation can be slow; generated answers may be incomplete or insufficiently grounded. Comparison claims can be incomplete and must be checked against cited passages. Trends are corpus-specific; gap candidates need expert review. Large frontend chunks remain and backend latency under extended stress is not established. Extended deployment stress testing and live unauthorized-account verification remain incomplete. Future research could improve independently judged corpora, scientific PDF parsing, reranking, claim-evidence validation, expert-reviewed gap analysis, accessibility, durable jobs, authentication, and deployment security. These are proposals, not implemented features.

## Documentation and references

- [Academic report](docs/PROJECT_REPORT.md), [abstract](docs/PROJECT_ABSTRACT.md), [references](docs/REFERENCES.md), [viva guide](docs/VIVA_PREPARATION.md), [presentation outline](docs/PRESENTATION_OUTLINE.md).
- [Architecture](docs/SYSTEM_ARCHITECTURE.md), [database](docs/DATABASE_DESIGN.md), [API](docs/API_DOCUMENTATION.md), [developer guide](docs/BACKEND_DEVELOPER_GUIDE.md), [NLP methodology](docs/NLP_METHODOLOGY.md).
- [Testing/evaluation](docs/TESTING_AND_EVALUATION.md), [demo workflow](docs/DEMO_WORKFLOW.md), [user manual](docs/USER_MANUAL.md), [installation](docs/INSTALLATION_GUIDE.md), [limitations](docs/LIMITATIONS_AND_FUTURE_SCOPE.md).
- [Stage 8](evaluation/STAGE8_EVALUATION_REPORT.md), [Stage 8.1](evaluation/STAGE8_1_IMPROVEMENT_REPORT.md), [sanitized 11.7 metrics](evaluation/sanitized_stage11_7_metrics.json), [sanitized 11.8 metrics](evaluation/sanitized_stage11_8_metrics.json).

The bibliography in `docs/REFERENCES.md` has 27 references. Selected primary sources: Vaswani et al., [Attention Is All You Need](https://proceedings.neurips.cc/paper/7181--attention-is-all-you-need); Devlin et al., [BERT](https://aclanthology.org/N19-1423/); Reimers and Gurevych, [Sentence-BERT](https://aclanthology.org/D19-1410/); Wang et al., [MiniLM](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html); Lewis et al., [Retrieval-Augmented Generation](https://papers.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html); Robertson, [Understanding Inverse Document Frequency](https://doi.org/10.1108/00220410410560582); and Lee and Seung, [Algorithms for Non-negative Matrix Factorization](https://papers.nips.cc/paper/2000/hash/f9d1152547c0bde01830b7e8bd60024c-Abstract.html). Software/model acknowledgements and official links are in the full bibliography. These works are background references, not claims about the evaluation corpus.

## Author and licensing

Author name, institution, supervisor, email and profile were not verified and are omitted. Add confirmed information only if needed. No `LICENSE` file exists; a license decision is required before describing the code as open source. No license was selected here.

## GitHub repository preparation

This repository is [Bodigestanley/ContextIQ_NLP](https://github.com/Bodigestanley/ContextIQ_NLP). The local `main` HEAD and cached `origin/main` both resolve to `a9cf120`, as supplied for this review. A live remote check could not authenticate in this environment. The production Vercel URL is [https://context-iq-nlp.vercel.app](https://context-iq-nlp.vercel.app), but its deployed commit SHA could not be independently verified. This documentation review does not stage, commit, push, or deploy changes.

**Suggested description:** ContextIQ is a local NLP-powered research intelligence platform for scientific PDF analysis, semantic search, evidence-based RAG, paper comparison, knowledge graphs, topic modeling and research-gap exploration.

**Suggested topics:** `natural-language-processing`, `research-paper-analysis`, `semantic-search`, `retrieval-augmented-generation`, `fastapi`, `react`, `ollama`, `academic-project`.

Before publishing, review the proposed file list and confirm the repository URL/account, visibility, licensing preference, and any author details. `.gitignore` does not erase previously committed history.



