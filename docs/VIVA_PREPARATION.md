# ContextIQ Viva Preparation — 45 Questions

Answers describe the current code and experiments. Do not present provisional metrics as independent accuracy.

## Project and architecture

1. **What problem does ContextIQ address?** It organizes research PDFs and helps users inspect language features, retrieve source passages, compare selected papers, and explore corpus-level patterns.
2. **Why build a research-paper analyzer?** Manual navigation across papers is repetitive; integrated page-aware extraction/search can help users locate material for further reading.
3. **What is the main contribution?** An integrated local workflow from PDF storage/extraction through NLP, semantic indexing, evidence-linked exploratory analyses, and a local Assistant.
4. **What does “local-first” mean here?** SQLite, uploaded PDFs, NLP/model caches and Ollama run locally; no paid cloud model API or hosted vector store is used.
5. **Describe the architecture.** React/Vite SPA → Axios → FastAPI routes/services → SQLAlchemy/SQLite plus local PDF/text storage; Sentence Transformers and Ollama are local runtime dependencies.
6. **Why SQLite?** It is embedded, requires no separate DB service, and suits a local prototype and this corpus. It is not a multi-tenant database architecture.
7. **How do run endpoints work?** Several create endpoints persist a queued record then schedule FastAPI `BackgroundTasks` work in the API process; clients poll saved status. This is not a durable distributed queue.
8. **What is the data-preservation model?** Source PDF, extracted pages, versioned NLP output, indexed chunks, and saved run history are stored separately. Deleting the project database is not part of normal setup.

## NLP and information retrieval

9. **What is tokenization?** Splitting text into sentence and word/token units for downstream processing; the project uses NLTK with regex fallback.
10. **Why normalize text?** Consistent Unicode, line endings, and whitespace reduce avoidable formatting variation without deleting scientific punctuation.
11. **What do stop-word removal and stemming do?** Stop-word removal drops common function words; Porter stemming heuristically reduces suffix variants. Neither understands domain meaning.
12. **What is lemmatization?** Mapping a token to a dictionary/canonical form using language context; spaCy provides it when its model is installed.
13. **What is NER?** Labeling spans such as organizations or persons using a learned model. ContextIQ uses general spaCy English NER, so technical terms and acronyms can be misclassified.
14. **How are keywords ranked?** By filtered token frequency and relative frequency; TF-IDF is separately calculated using scikit-learn.
15. **What is TF-IDF?** A term frequency weighted by inverse document frequency; common terms across a selected collection are downweighted.
16. **What TF-IDF configuration is used for single-paper analysis?** Custom whitespace-tokenized counts, max 5,000 features, L2 normalization, default smoothed IDF. With one fitted document the IDF term is constant across observed terms.
17. **How does semantic search work?** It embeds query/chunks with the same pinned MiniLM model, checks freshness, computes cosine similarity, filters threshold and returns top passages with page metadata.
18. **What is cosine similarity?** The dot product of L2-normalized vectors; it measures angular closeness, not probability or proof that a passage answers a claim.
19. **Why use sentence embeddings?** They can represent some semantic similarity despite wording differences; actual benchmark performance must be measured for the corpus.
20. **What is MiniLM?** A compact Transformer model family trained using self-attention distillation. The specific sentence-transformer artifact is used as-is; it is not fine-tuned by this project.
21. **Why did TF-IDF outperform MiniLM?** On the provisional Stage 8 judgments, lexical overlap likely aligned better with the labeled chunks in this small technical corpus, while embeddings may have ranked related-but-not-exact passages. The test set is too small to infer a universal cause.
22. **Why was RRF not adopted?** It added about 15 ms median over TF-IDF/semantic-only fusion in the Stage 8.1 matched diagnostic without improving Stage 8 P/R/Hit@5 enough to justify the complexity; tiny heldout top-one gains were insufficient.

## Topic and cross-paper analysis

23. **What is NMF?** A factorization `X≈WH`, with nonnegative document-topic weights and topic-term weights. Here `X` is TF-IDF and rows of `W` are normalized for presentation.
24. **Are NMF weights probabilities?** No. They are normalized model associations, not calibrated probabilities.
25. **How does K-Means work?** It assigns vectors to k centroids, updating centroids to reduce within-cluster squared distance; this implementation uses Lloyd's algorithm and normalized means of stored paper chunks.
26. **What does silhouette measure?** Relative geometric separation/cohesion under a selected distance metric. It does not prove clusters represent scientific domains.
27. **Why use PCA?** To project high-dimensional document vectors into two coordinates for visual inspection. Information is lost and projected distances are not exact original-space cosine distances.
28. **How is the knowledge graph constructed?** Concepts/entities with source evidence become nodes; document mentions, same-sentence co-occurrence and selected-corpus overlap become edges. Co-occurrence is not causation.
29. **What does research-gap discovery actually do?** It finds author-stated limitations/future work and selected-corpus coverage candidates using section-aware rules, groups similar sentences, then ranks them with an explicit heuristic.
30. **Does a gap candidate prove novelty?** No. It is scoped to selected documents and is a follow-up lead; a full literature review and expert assessment are required.
31. **Why can’t missing publication years be filled in automatically?** Metadata may not exist or text cues can be a copyright date. ContextIQ preserves unknown/provenance rather than inventing bibliographic facts.

## RAG and grounding

32. **What is RAG?** Retrieval-augmented generation passes selected retrieved text to an LLM at inference time to condition an answer on external evidence.
33. **Why use Ollama and Qwen?** Ollama serves a local model endpoint; `qwen2.5:3b` was selected for CPU-local operation and was already installed for this project. Local deployment avoids sending documents to a hosted model API, though inference is slow.
34. **Why did baseline RAG abstain on all six questions?** Retrieval analysis found a supporting BERT chunk ranked 17th and absent from top five, and the cross-paper request lacked a Transformer passage. For other questions supporting text reached context but Qwen still abstained. Historical raw model output was not retained.
35. **What does the Stage 8.1 result of 2/4 establish?** Only that two answers among four provisionally answerable prompts were source-reviewed as supported in that six-request diagnostic configuration. It is not independent accuracy and does not prove the fully final guard was tested on all six.
36. **Why can a valid citation be misleading?** A citation ID may map to the correct retrieved chunk/page while that passage does not entail the associated sentence. Structural linkage and semantic support are different checks.
37. **What was the `C1` failure?** Qwen used the reserved retrieved-source label `C1` as the supposed grant number. The first run passed structural validation; after a narrow guard, the exact real-model request was rejected with HTTP 502. It was not rerun across all six questions.
38. **What happens when the Assistant abstains?** It returns an insufficient-evidence state; retrieved excerpts may appear separately as extractive previews, not as generated answers or citations.
39. **Why is unsupported numeric output checked?** A numeric claim absent from its cited passage is a detectable high-risk pattern. Such heuristics catch some errors but cannot determine general entailment.
40. **Why not use a larger cloud model?** The project requirements prioritized local CPU operation, privacy, and no paid APIs. This creates latency and quality limitations that should be acknowledged.

## Evaluation, software quality and security

41. **What is Precision@K?** Relevant retrieved chunks in the top K divided by K.
42. **What is Recall@K?** Retrieved relevant chunks in the top K divided by all annotated relevant chunks for the query.
43. **What is MRR?** Mean reciprocal rank of the first judged relevant result. Report the candidate depth used; Stage 8.1 uses depth up to 100.
44. **Why is the evaluation provisional?** The 20-question retrieval set has incomplete coding-agent relevance labels and no independent human review; absences from judgments are not negatives.
45. **Why do 145 passing backend tests not mean 100% accuracy?** Tests validate code paths and invariants with controlled cases. NLP relevance, NER correctness, claim entailment, and scientific novelty require separate representative, independently reviewed data.
46. **What security limitation matters most?** Local mode is unauthenticated and should stay on loopback. Private Tailscale mode adds identity allow-listing and per-user data partitioning, but live unauthorized-account testing and independent security review remain incomplete; local files must still be protected.
47. **What is a safe demo fallback?** Use saved Stage 8/8.1 JSON results and clearly identify them as historical; do not imply a live Qwen answer if generation abstains/errors.
48. **What is the next evidence-focused improvement?** Build a larger independently annotated retrieval/claim-support benchmark and evaluate retrieval and guarded RAG without repeatedly tuning on the final set.
