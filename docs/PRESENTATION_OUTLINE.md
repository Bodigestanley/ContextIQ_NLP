# Academic Presentation Outline (18 slides)

Target length: approximately 10–12 minutes plus the optional 5–8 minute application demonstration. Use genuine saved figures; do not paste the private CV or fabricate UI screenshots.

| # | Slide | Key content and speaker note | Suggested visual |
|---:|---|---|---|
| 1 | Title | ContextIQ; student/institution placeholders; state local research-paper analysis scope. | Title page/real landing screenshot if captured. |
| 2 | Problem statement | Manual paper review is time-consuming; lexical search misses paraphrase; generation can mislead. | Simple workflow diagram. |
| 3 | Motivation and objectives | Document management, inspectable NLP, retrieval, comparison and corpus exploration. | Objective list. |
| 4 | Related foundations | TF-IDF, Transformer/Sentence-BERT, RAG, NMF/clustering. Methodological references, not corpus claims. | 4 blocks with citations [1], [3], [6], [10]. |
| 5 | Implemented scope | 10 eligible papers, 265 pages, 571 research chunks; 11 total docs includes preserved CV. | Document count summary; avoid title/private content. |
| 6 | Overall architecture | React/Vite → FastAPI → SQLite/files + local models/Ollama. No cloud vector database. | `01_system_architecture.mmd`. |
| 7 | PDF and NLP pipeline | Page extraction then NLTK/spaCy/sklearn, with warnings/fallbacks. | `02_nlp_pipeline.mmd`. |
| 8 | Semantic index/search | 450 approximate-token chunks, 75 overlap, pinned MiniLM, cosine ranking. | `04_semantic_pipeline.mmd`; Stage8 search figure. |
| 9 | RAG and evidence checks | Retrieved context → Qwen → parsed claim IDs → database page metadata. Structural validation ≠ entailment. | `05_rag_sequence.mmd`. |
| 10 | Multi-paper comparison | Selected papers, similarity/keywords/evidence, paper-specific assertions. Historical GLUE flaw remains flagged. | `06_comparison.mmd`. |
| 11 | Cross-paper knowledge | Concepts, named entities, evidence references and bounded graph; co-occurrence caveat. | `07_knowledge.mmd`. |
| 12 | Topics and clusters | TF-IDF/NMF topics, K-Means, PCA projection, corpus-only grouping. | `08_trends.mmd` or saved topic chart. |
| 13 | Research-gap candidates | Section-aware limitation/future-work extraction and weighted ranking; not novelty detection. | `09_research_gaps.mmd`. |
| 14 | Evaluation design | 20 provisional retrieval questions, 6 real-Qwen prompts; five additional frozen questions; annotation limits. | `stage8_1_metrics.svg`. |
| 15 | Retrieval results | Original Stage 8 TF-IDF vs MiniLM; Stage8.1 RRF measured/not adopted, differing methods kept separate. | `stage8_retrieval_quality.svg` and `stage8_1_metrics.svg`. |
| 16 | Assistant results | Stage 8 0/4; Stage 8.1 2/4, one incomplete/one unsupported extra; later source-label guard check blocked. | `stage8_rag_durations.svg`; outcome table. |
| 17 | Limitations and conclusion | Small corpus, provisional labels, CPU latency, citations not entailment, local-only/no auth. | Concise limitation panel. |
| 18 | Live demo / questions | 5–8 minute workflow; if LLM abstains, switch to labeled saved artifacts. | Actual captured app screenshot only if available. |

## Suggested delivery notes

- Explicitly label the corpus-specific figures and provisional annotations.
- Do not call 2/4 “accuracy”; call it source-reviewed coverage on four provisional answerable Stage8.1 diagnostic questions.
- Do not merge post-guard R06 with the six-request diagnostic into an artificial final score.
- Be clear that RRF appears only in experimental analysis.
- Use `DEMO_WORKFLOW.md` for a timed sequence and contingency.

## Creating the editable PPTX

No PowerPoint-generation library or presentation authoring tool was installed in the verified environment, so no `.pptx` is supplied. To create one later, open PowerPoint or LibreOffice Impress, start a 16:9 presentation, create 18 slides in the order above, and copy each title, key content, and speaker note into its slide. Render linked Mermaid diagrams to SVG/PNG with a compatible renderer before inserting them. Use only the existing aggregate evaluation figures from `docs/figures/`. Add screenshots only after manually capturing genuine app screens with non-private demo data. Replace student/institution placeholders with verified, authorized information, then save as `ContextIQ_Presentation.pptx` and proofread the exported file.
