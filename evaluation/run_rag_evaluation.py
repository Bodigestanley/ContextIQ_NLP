"""Sequential real-model RAG evaluation. Uses the running local ContextIQ API."""
import hashlib,json,time,urllib.request,urllib.error,sqlite3
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
source=json.loads((ROOT/'evaluation/rag_questions.json').read_text(encoding='utf-8'))
out=ROOT/'evaluation/rag_results.json'
try: results=json.loads(out.read_text(encoding='utf-8'))['results']
except (OSError,ValueError,KeyError): results=[]
done={r['id'] for r in results}
db_path=ROOT/'backend/storage/contextiq.db'
db=sqlite3.connect(f'file:{db_path.as_posix()}?mode=ro',uri=True); db.row_factory=sqlite3.Row; db.execute('pragma query_only=on')
for q in source['questions']:
    if q['id'] in done: continue
    payload=json.dumps({'question':q['question'],'document_ids':q['document_ids'],'top_k':5},ensure_ascii=False).encode()
    req=urllib.request.Request('http://127.0.0.1:8000/api/assistant/chat',data=payload,headers={'Content-Type':'application/json'},method='POST')
    start=time.perf_counter(); print(f"Starting {q['id']} (real local Qwen; sequential)",flush=True)
    try:
        with urllib.request.urlopen(req,timeout=240) as resp:
            body=json.loads(resp.read().decode('utf-8')); status=resp.status
    except urllib.error.HTTPError as exc:
        status=exc.code
        try: body=json.loads(exc.read().decode('utf-8'))
        except Exception: body={'detail':'HTTP error; response body unavailable'}
    except Exception as exc:
        status=None; body={'detail':type(exc).__name__+': '+str(exc)}
    elapsed=(time.perf_counter()-start)*1000
    citations=body.get('citations',[]) if isinstance(body,dict) else []
    citation_checks=[]
    for citation in citations:
        source=db.execute('select document_id,page_start,page_end from semantic_chunks where chunk_id=?',(citation.get('chunk_id'),)).fetchone()
        citation_checks.append({'citation_id':citation.get('citation_id'),'valid_database_mapping':bool(source and source['document_id']==citation.get('document_id') and source['page_start']==citation.get('page_start') and source['page_end']==citation.get('page_end') and citation.get('document_id') in q['document_ids'])})
    entry={'id':q['id'],'question':q['question'],'document_ids':q['document_ids'],'expected_answerable':q['expected_answerable'],
      'http_status':status,'request_elapsed_ms':round(elapsed,2),'answer':body.get('answer') if isinstance(body,dict) else None,
      'grounding_status':body.get('grounding_status') if isinstance(body,dict) else None,'insufficient_evidence':body.get('insufficient_evidence') if isinstance(body,dict) else None,
      'retrieved_passage_count':body.get('retrieved_passage_count') if isinstance(body,dict) else None,'retrieval_time_ms':body.get('retrieval_time_ms') if isinstance(body,dict) else None,
      'generation_time_ms':body.get('generation_time_ms') if isinstance(body,dict) else None,'citation_count':len(citations),
      'citations':[{'citation_id':c.get('citation_id'),'document_id':c.get('document_id'),'document_title':c.get('document_title'),'chunk_id':c.get('chunk_id'),'page_start':c.get('page_start'),'page_end':c.get('page_end'),'supporting_passage_sha256':hashlib.sha256((c.get('supporting_passage') or '').encode()).hexdigest()} for c in citations],
      'citation_mapping_checks':citation_checks,'all_citation_mappings_valid':all(x['valid_database_mapping'] for x in citation_checks),
      'error_detail':body.get('detail') if isinstance(body,dict) and status and status>=400 else None,
      'answer_support_assessment':'pending provisional manual review; Qwen is not used as judge'}
    results.append(entry)
    out.write_text(json.dumps({'model':'qwen2.5:3b','real_model_api':True,'sequential':True,'corpus_database_not_modified':True,'results':results},indent=2,ensure_ascii=False),encoding='utf-8')
    print(f"Finished {q['id']}: HTTP {status}; {entry['generation_time_ms']} ms generation; {len(citations)} citations; {entry['grounding_status']}",flush=True)
print(f"Saved {len(results)} real inference records to {out}")
db.close()
