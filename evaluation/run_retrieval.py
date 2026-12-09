"""Read-only Stage 8 retrieval and saved-run evaluation. Run from backend/."""
from __future__ import annotations

import hashlib, json, sqlite3, statistics, time
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from app.services.semantic.embeddings import embed_texts, vector_from_blob, model_version

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "backend" / "storage" / "contextiq.db"
OUT = ROOT / "evaluation"
dataset_path = OUT / "dataset.json"
dataset_bytes = dataset_path.read_bytes()
dataset = json.loads(dataset_bytes)
conn = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
conn.row_factory = sqlite3.Row
conn.execute("pragma query_only=on")
rows = conn.execute("""
 SELECT s.chunk_id,s.document_id,d.title,s.page_start,s.page_end,s.chunk_text,s.embedding,s.embedding_dimension,s.embedding_model
 FROM semantic_chunks s JOIN documents d ON d.id=s.document_id
 JOIN semantic_index_jobs j ON j.document_id=s.document_id
 WHERE j.status='indexed' AND j.embedding_model=? AND j.source_hash=s.source_hash
 AND s.embedding_model=? AND s.embedding_status='indexed'
 AND d.id != 'd3464cd0-9b93-4f1c-82e1-64cc6d78d221'
 ORDER BY s.document_id,s.chunk_index
""", (model_version(), model_version())).fetchall()
if not rows:
    raise SystemExit("No current eligible indexed research chunks found")
texts = [r["chunk_text"] for r in rows]
ids = [r["chunk_id"] for r in rows]
vectors = np.stack([vector_from_blob(r["embedding"], r["embedding_dimension"]) for r in rows])
vectorizer = TfidfVectorizer(max_features=100000, ngram_range=(1,2), sublinear_tf=True)
tfidf = vectorizer.fit_transform(texts)
queries = [q["question"] for q in dataset["questions"]]
embed_start = time.perf_counter()
qvectors, _ = embed_texts(queries, allow_download=False)
embedding_ms = (time.perf_counter()-embed_start)*1000
records=[]; by_id={r["chunk_id"]:r for r in rows}
for qindex,q in enumerate(dataset["questions"]):
    qtf = vectorizer.transform([q["question"]])
    tf_scores = cosine_similarity(qtf, tfidf).ravel()
    sem_scores = vectors @ qvectors[qindex]
    permitted = set(q["document_ids"])
    eligible = np.array([r["document_id"] in permitted for r in rows])
    tf_scores[~eligible] = -1
    sem_scores[~eligible] = -1
    def order(scores):
        return np.argsort(-scores, kind="stable")[:5]
    ti=order(tf_scores); si=order(sem_scores)
    def item(i,score):
        r=rows[int(i)]
        return {"chunk_id":r["chunk_id"],"document_id":r["document_id"],"title":r["title"],"page_start":r["page_start"],"page_end":r["page_end"],"score":round(float(score),6)}
    relevant=set(q["relevant_chunk_ids"])
    def metrics(indices):
        found=[ids[int(i)] for i in indices]
        hits=[int(cid in relevant) for cid in found]
        reciprocal=next((1/(rank+1) for rank,hit in enumerate(hits) if hit),0.0)
        return {"precision_at_5":sum(hits)/5,"recall_at_5":(sum(hits)/len(relevant) if relevant else None),"hit_rate_at_5":int(any(hits)),"reciprocal_rank":reciprocal}
    # Warm ranking timings; query encoding is reported separately for MiniLM.
    tf_times=[]; sem_times=[]
    for _ in range(5):
        t=time.perf_counter(); cosine_similarity(qtf,tfidf).ravel(); tf_times.append((time.perf_counter()-t)*1000)
        t=time.perf_counter(); vectors @ qvectors[qindex]; sem_times.append((time.perf_counter()-t)*1000)
    records.append({"question_id":q["id"],"question":q["question"],"answerable":q["answerable"],"document_ids":q["document_ids"],"relevant_chunk_ids":sorted(relevant),
      "tfidf":{"results":[item(i,tf_scores[i]) for i in ti],"metrics":metrics(ti),"ranking_latency_ms_median":round(statistics.median(tf_times),4)},
      "minilm":{"results":[item(i,sem_scores[i]) for i in si],"metrics":metrics(si),"ranking_latency_ms_median":round(statistics.median(sem_times),4)}})

def aggregate(key):
    eligible_records=[r[key]["metrics"] for r in records if r["answerable"]]
    return {m:round(statistics.mean(v for v in (x[m] for x in eligible_records) if v is not None),4) for m in ("precision_at_5","recall_at_5","hit_rate_at_5","reciprocal_rank")}
answerable_count=sum(1 for q in dataset["questions"] if q["answerable"])
result={"dataset_sha256":hashlib.sha256(dataset_bytes).hexdigest(),"annotation_status":dataset["annotation_status"],"database_read_only":True,"excluded_document_ids":["d3464cd0-9b93-4f1c-82e1-64cc6d78d221"],"eligible_paper_count":len({r['document_id'] for r in rows}),"chunk_count":len(rows),"embedding_model":model_version(),"query_embedding_batch_ms":round(embedding_ms,2),"metrics_denominator":f"{answerable_count} answerable provisional queries; relevance labels are incomplete and provisional; unjudged chunks are not asserted irrelevant","aggregate":{"tfidf":aggregate("tfidf"),"minilm":aggregate("minilm"),"latency_ms":{"tfidf_ranking_median":round(statistics.median(r['tfidf']['ranking_latency_ms_median'] for r in records),4),"minilm_ranking_median":round(statistics.median(r['minilm']['ranking_latency_ms_median'] for r in records),4)}},"questions":records}
(OUT / "retrieval_results.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
(OUT / "metrics.json").write_text(json.dumps({k:v for k,v in result.items() if k!="questions"},indent=2,ensure_ascii=False),encoding="utf-8")
print(json.dumps({k:v for k,v in result.items() if k!="questions"},indent=2))
