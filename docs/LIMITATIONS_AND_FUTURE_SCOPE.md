# Limitations and Future Scope

## Current limitations

### Corpus and annotations

The corpus includes 10 eligible research papers and is too small and heterogeneous to represent an academic field. The evaluation question sets and relevant chunk IDs are provisional and coding-agent annotated. Relevance labels are incomplete; no independent domain annotator gold set exists. Keyword metadata is sparse. Quantitative NER precision/recall was appropriately withheld because independent span/category labels do not exist.

### PDF and NLP quality

PyMuPDF extracts selectable text but does not OCR scanned documents or reconstruct complex tables/figures. Text order/encoding may be affected by PDF layout. General NLTK/spaCy English resources may mishandle scientific symbols, acronyms, compound words, abbreviations, named datasets, organizations, and technical entities. Frequency and TF-IDF weights do not measure scientific importance.

### Retrieval and generation

MiniLM top-five retrieval underperformed TF-IDF on the saved Stage 8 provisional set. Cosine similarity is not relevance probability or entailment. RRF was measured offline and not integrated. Stage 8 RAG returned no supported answers among four provisionally answerable queries, though unsupported prompts abstained. Stage 8.1 produced two source-reviewed supported answers of four answerable prompts, alongside an incomplete response and an unsupported extra claim. A separate real-model test revealed the model could use `C1` as a factual answer; a narrow guard subsequently rejected that pattern. The six-request corpus was not rerun against the complete final guard configuration. Structural citation identity/page verification does not prove the claim follows from the passage.

### Research intelligence

Concept overlap can be lexical rather than conceptual; graph co-occurrence is not causal or evidentiary agreement. NMF topics, K-Means clusters, PCA projections, cosine comparisons and silhouette describe mathematical groupings, not scientifically established categories/trends. Publication dates can be weak source cues or copyright years. Research-gap output is based on patterns in the selected papers and source-stated limitations/future work. It is not global scholarly novelty detection. One saved historical paper-comparison claim about GLUE across two papers was flagged unsupported; the stored record remains unchanged.

### Performance and security

Local CPU Qwen generation took roughly 50 to 68 seconds for generated responses in the Stage 8.1 diagnostic, and prior responses often took longer. First model load/index can be costly. Vite warns about minified hero/chart chunks above 500 kB. Local mode has no authentication and should remain on loopback. Private remote mode adds an identity allow-list and per-user data partitioning but has not received an independent security review; live unauthorized-account verification and extended stress testing remain incomplete. Private PDFs, extracted text, model cache, local database and `.env` are sensitive files.

## Future work (not implemented)

1. Create a larger, independently reviewed source-grounded benchmark with multiple relevant/irrelevant passages and claim-level support judgments.
2. Improve retrieval with controlled domain-specific embeddings, lexical+dense reranking, adaptive chunking, and question-specific evidence coverage; compare latency and quality before deployment.
3. Evaluate domain-aware NER and terminology linking; retain source-span provenance.
4. Add layout/OCR support for scanned documents with explicit per-page OCR quality and a user-controlled privacy decision.
5. Improve structured claim-level attribution, entailment review, and abstention tests without treating a classifier score as proof.
6. Add academic metadata extraction with source provenance and human correction.
7. Test reproducibility and topic/cluster stability across corpus perturbations; obtain expert review of gap candidates.
8. Profile and optimize CPU inference, model loading, chunking, memory and frontend bundles.
9. For broader multi-user use, strengthen authentication/authorization, validate data isolation, establish backups, and complete an independent threat model and security review before deployment.

Every item above is future work, not a delivered feature.
