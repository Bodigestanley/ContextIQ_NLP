# NLP Methodology and Algorithms

This document describes deployed production methods. RRF is explicitly marked as an offline experimental alternative. Core implementation paths are under `backend/app/services/nlp/`, `backend/app/services/semantic/`, `backend/app/services/knowledge.py`, `trends.py`, `research_gaps.py`, `comparison.py`, and `rag.py`.

## 1. PDF text extraction

**Purpose/input:** read PDF bytes from a validated upload. **Implementation:** `backend/app/services/pdf_service.py`, PyMuPDF. The service streams to a size-bounded temporary file, checks extension/MIME and PDF/password validity, extracts per-page selectable text, page count, and available PDF metadata, and writes the original PDF plus extracted page JSON. A SHA-256 duplicate comparison runs among same-size stored files. Output includes page-numbered text and a processing state. **Limit:** scanned/blank PDFs are retained as no-text; OCR, tables, figures, and complex reading-order reconstruction are not implemented.

## 2. Text cleaning and tokenization

`normalize_text` applies Unicode NFKC, normalizes newlines/nonbreaking spaces, removes control/format characters except selected joiners, collapses line whitespace, and preserves scientific punctuation. NLTK sentence and word tokenizers are preferred; local regex fallbacks are used if tokenizer data is missing. English stop words are removed using local NLTK data or a fallback vocabulary; protected technical words are retained. **Limit:** English rules may be poor for multilingual text, equations, identifiers, and noisy PDF output.

Porter stemming applies a heuristic suffix reduction to filtered tokens. spaCy `en_core_web_sm` provides lemmatization, POS, and NER when available; token samples and entity results are saved with capability/warning metadata. It is general-purpose English NER, not domain-trained entity linking. Keyword output counts filtered alphabetic tokens, ranks by descending count with lexical tie-breaking, and reports relative count over meaningful tokens.

## 3. TF-IDF and lexical comparison

For token term `t` and document `d`, the one-document feature uses scikit-learn `TfidfVectorizer` with custom whitespace tokens, lowercase already applied, L2 normalization, maximum 5,000 features, and the library's remaining defaults. The scikit-learn default smoothed IDF is:

\[
\operatorname{idf}(t)=\log\left(\frac{1+n}{1+\operatorname{df}(t)}\right)+1,
\qquad
\operatorname{tfidf}(t,d)=\operatorname{tf}(t,d)\operatorname{idf}(t).
\]

Each row is L2-normalized. In a single-document fit, IDF weights are shared across observed terms, so relative frequency largely determines within-paper term ordering. Corpus TF-IDF fits the selected documents together and therefore has a corpus-relative meaning. These weights are not probabilities, scientific importance, or truth scores.

## 4. Abstract detection

`abstract_analysis.py` accepts a clearly labeled abstract section (with bounded section detection), tokenizes it, and derives word count/key terms/text-supported objective candidates. If no clearly labeled abstract exists, it reports not found; it does not substitute the full paper. Metadata abstract fields may also be present from extraction when PDF metadata provides them. Missing abstracts remain missing.

## 5. Chunking and sentence embeddings

Semantic chunking (`semantic/chunking.py`) segments page text by paragraphs and sentence punctuation. The default target is 450 Unicode word/punctuation-approximation tokens with 75-token overlap; page start/end are retained. Long sentence text is windowed. Chunks are bounded by 10,000 per document by default.

The production model is the pinned local `sentence-transformers/all-MiniLM-L6-v2` artifact at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Its runtime vectors have 384 dimensions and are normalized. The embedding service windows inputs that exceed the model's 256-token input limit using overlap, then averages/renormalizes window vectors for a chunk. It stores float32 bytes, model/revision, dimension, source hash, and status in SQLite. It does not retrain or fine-tune the model.

## 6. Cosine similarity and production retrieval

For normalized query `q` and chunk vector `x`, cosine similarity is:

\[
\cos(q,x)=\frac{q\cdot x}{\|q\|_2\|x\|_2}=q\cdot x
\]

The retrieval service loads only chunks whose index job, source hash, model revision, and embedding state are current. It filters by selected document IDs and minimum cosine similarity (default 0.25), sorts descending by score with document ID/chunk index tie-breaks, and returns top K. Stage 8.1 optionally reserves the top qualifying chunk from every explicitly selected paper for Assistant requests only when selected-paper count is greater than one and no more than top K; it then fills remaining positions by global rank. Ordinary Semantic Search and one-paper Assistant retrieval retain standard ranking. Scores are not confidence or entailment probabilities.

### RRF experimental alternative (not deployed)

The offline Stage 8.1 experiment computed:

\[
\operatorname{RRF}(d)=\sum_{r\in\{\text{TF-IDF, MiniLM}\}}\frac{1}{k+\operatorname{rank}_r(d)},\qquad k=60.
\]

Each ranker contributed up to 100 candidates; an absent candidate contributes zero. Deterministic ties used document ID then chunk index. The experiment rebuilt TF-IDF once for the evaluation, not for each question. RRF remains an experiment because it did not justify added query latency or improve top-five results on the main diagnostic set.

## 7. RAG Assistant

The endpoint retrieves a bounded set of current chunks, makes compact JSON context entries with stable `C1`, `C2`, … IDs and actual document/page metadata, and asks loopback Ollama to produce JSON claims. Current Assistant context limit is 8,000 characters (`RAG_ASSISTANT_CONTEXT_CHARS`); model output/context window limits are also configured. `qwen2.5:3b` is the local configured model. Input passages are framed as untrusted data. Backend parses optional Markdown fences, validates a Pydantic structure, verifies citation IDs against the actual context, adds citations from database metadata, rejects several page/quote/number/citation-label errors, and returns an insufficient-evidence state or HTTP error. A process-local lock allows one generation at a time. An abstention can include a separate, clearly labeled extractive preview; it is not a generated answer.

Validation has known limitations: a valid citation can point to a passage that does not entail a claim; tests and ID/page checks are not a full semantic judge. Stage 8.1 measured 2/4 source-reviewed supported answers on its six-request diagnostic (four were answerable), with one incomplete answer and one unsupported extra-claim response. The exact final guarded configuration was only checked with a targeted repeat, not all six questions. Never report the diagnostic as independent accuracy.

## 8. Paper comparison

Selected papers must pass readiness: extracted text, current NLP analysis, and current semantic index. The service calculates pairwise similarity from document-level means of saved chunk vectors and summarizes saved keyword overlap. It selects at most two relevant passages per selected paper with a query derived from comparison terms, then issues one constrained local-model structured generation. Output assertions have paper-specific evidence IDs and role labels (proposed/used/evaluated/mentioned/related work/other). Validation ensures passage ownership and checks named technical/benchmark anchors and role cues. These are safeguards against a demonstrated cross-paper GLUE attribution, not general entailment tests.

## 9. Knowledge concept extraction and graph

Candidate terms/entities draw from saved per-paper NLP terms/entities, noun-phrase candidates and source chunks. Normalized concepts are counted in extracted text and ranked with:

\[
S_{knowledge}=0.65\left(\frac{\text{papers containing concept}}{\text{selected papers}}\right)+0.35\left(\frac{\text{observed occurrences}}{\text{maximum occurrences in run}}\right).
\]

Minimum document frequency and result caps apply. Evidence references point to stored chunks/pages. Graph edges include `mentioned_in`, within-sentence `co_occurs_with`, selected-corpus shared concepts, and cautious methodology-oriented associations. Co-occurrence does not imply causation, agreement, or use. Limits are configurable (default graph cap 120 nodes/250 edges); the saved corpus graph reached 111 nodes and 250 edges.

## 10. Topic modelling, K-Means, and PCA

The trend service builds a selected-document TF-IDF matrix with Unicode normalization, front-matter/reference trimming heuristics, 1–2 grams, sublinear term frequency, max feature default 3,000 (bounded by 10,000), a stop list, and deterministic random state 42. NMF uses coordinate descent, Frobenius loss, `nndsvda` initialization, max 500 iterations, tolerance 1e-4, and requested/default topic count (default 5, max 12). The nonnegative matrix factorization is:

\[
X\approx WH,\quad X,W,H\ge 0,
\]

where `X` is the TF-IDF document-term matrix, `W` document-topic weights, and `H` topic-term weights. Per-document `W` rows are normalized to sum to one for display; they are associations, not calibrated probabilities. Topic term labels are extracted from top terms and do not establish that a paper explicitly named the topic.

For clustering, the service computes the mean stored chunk embedding per document and L2-normalizes it. K-Means uses Lloyd's algorithm, `n_init=10`, random state 42. If not user-specified, candidate k values are 2 through `min(6, n−1, unique-vector-count)`; valid model results are selected by maximum cosine silhouette score. The objective is:

\[
\min_{C_1,\ldots,C_k}\sum_{j=1}^{k}\sum_{x_i\in C_j}\|x_i-\mu_j\|_2^2.
\]

Silhouette for a sample is `(b−a)/max(a,b)` with within-cluster distance `a` and nearest other-cluster distance `b`; implementation evaluates cosine silhouette. It indicates geometric partition separation, not scholarly validity.

PCA projects L2-normalized document means into two dimensions with scikit-learn full SVD. In centered data `X`, components are eigenvectors of covariance (or right singular vectors); projection is `Z=X V_2`. 2D plot distances are not equal to original high-dimensional cosine distances. Publication years are weak text/metadata cues with provenance and may be unknown; copyright dates are not silently treated as publication metadata.

## 11. Research-gap candidate extraction and ranking

This deterministic service scans current page-aware chunks, maps text to heuristic sections, excludes references/acknowledgments, and uses regular-expression cue sets to find author-stated future work, limitations, unresolved challenges, and selected-corpus coverage observations. Candidate texts are grouped with token Jaccard/SequenceMatcher similarities and associated with selected-corpus concepts/topics when evidence exists. It is not a global literature search, novelty detector, or LLM answer. Optional LLM refinement is rejected by the current endpoint.

For candidate `g`, evidence-strength component is:

\[
E=50\min(n_{rows}/3,1)+50\min(n_{papers}/2,1).
\]

Other present components are author-reported limitation support (100 when found), corpus coverage `100×mean(1−df(c)/N)`, semantic context score `100×similarity`, and author future-work support (100 when found). The configured weights are respectively 0.35, 0.25, 0.15, 0.15, and 0.10. The displayed priority is the weighted mean over **available components**; missing components are omitted and remaining weights are proportionally renormalized. This is a ranking heuristic, not a probability or novelty score. Every candidate should be read as an AI-assisted follow-up lead.

## 12. Evaluation measures

For relevant set `R`, retrieved set at K `A_K`, and ranked list `r_q`:

\[
P=\frac{TP}{TP+FP},\quad R_c=\frac{TP}{TP+FN},\quad F_1=\frac{2PR_c}{P+R_c}.
\]

\[
P@K=\frac{|A_K\cap R|}{K},\quad Recall@K=\frac{|A_K\cap R|}{|R|},\quad Hit@K=\mathbf{1}[A_K\cap R\ne\varnothing].
\]

\[
MRR=\frac{1}{|Q|}\sum_{q\in Q}\frac{1}{\operatorname{rank}_q(\text{first relevant result})}.
\]

Stage 8.1 retrieval diagnostics compute MRR over candidate depth up to 100; original Stage 8 saved metric uses its own code and should not be mixed with that diagnostic. Silhouette and token-metadata keyword agreement are defined in [Testing and Evaluation](TESTING_AND_EVALUATION.md). Metrics on incomplete labels are exploratory; lack of annotation is not a negative judgment.
