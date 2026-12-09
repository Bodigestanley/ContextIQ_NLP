"""Matched TF-IDF/MiniLM/RRF Stage 8.1 evaluation; read-only production DB."""
import csv,hashlib,json,sqlite3,statistics,time
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from app.services.semantic.embeddings import embed_texts,model_version,vector_from_blob

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'evaluation/stage8_1'; DB=ROOT/'backend/storage/contextiq.db'
baseline=json.loads((OUT/'baseline/dataset.json').read_text(encoding='utf8'))
additional=json.loads((OUT/'additional_questions.json').read_text(encoding='utf8'))
rag_questions=json.loads((OUT/'baseline/rag_questions.json').read_text(encoding='utf8'))
questions=[{'set':'stage8_diagnostic','id':q['id'],'question':q['question'],'document_ids':q['document_ids'],'relevant':q['relevant_chunk_ids'],'answerable':q['answerable']} for q in baseline['questions']]
rag_refs={'R01':['5414517f-a02b-4950-9221-de8c15524882'],'R02':['c004131b-3676-441d-b695-830427b0a764'],'R03':['111dee3f-f763-4830-9059-bbcf66b59c17'],'R04':['c004131b-3676-441d-b695-830427b0a764','5414517f-a02b-4950-9221-de8c15524882'],'R05':[],'R06':[]}
questions += [{'set':'stage8_rag_diagnostic','id':q['id'],'question':q['question'],'document_ids':q['document_ids'],'relevant':rag_refs[q['id']],'answerable':q['expected_answerable']} for q in rag_questions['questions']]
questions += [{'set':'additional_frozen','id':q['id'],'question':q['question'],'document_ids':q['document_ids'],'relevant':q['relevant_chunk_ids'],'answerable':q['answerable']} for q in additional['questions']]
c=sqlite3.connect(f'file:{DB.as_posix()}?mode=ro',uri=True); c.row_factory=sqlite3.Row; c.execute('pragma query_only=on')
rows=c.execute('''select s.chunk_id,s.document_id,d.title,s.page_start,s.page_end,s.chunk_index,s.chunk_text,s.embedding,s.embedding_dimension from semantic_chunks s join documents d on d.id=s.document_id join semantic_index_jobs j on j.document_id=s.document_id where j.status='indexed' and j.embedding_model=? and j.source_hash=s.source_hash and s.embedding_model=? and s.embedding_status='indexed' and d.id!='d3464cd0-9b93-4f1c-82e1-64cc6d78d221' order by s.document_id,s.chunk_index''',(model_version(),model_version())).fetchall()
texts=[x['chunk_text'] for x in rows]; chunk_ids=[x['chunk_id'] for x in rows]
vectors=np.stack([vector_from_blob(x['embedding'],x['embedding_dimension']) for x in rows])
vectorizer=TfidfVectorizer(max_features=100000,ngram_range=(1,2),sublinear_tf=True)
t=time.perf_counter(); tfidf=vectorizer.fit_transform(texts); lexical_build_ms=(time.perf_counter()-t)*1000
RRF_K=60; DEPTH=100
def rank(scores,allowed):
    ix=np.flatnonzero(allowed)
    return sorted(ix.tolist(),key=lambda i:(-float(scores[i]),rows[i]['document_id'],rows[i]['chunk_index']))[:DEPTH]
def fuse(lex,sem):
    score={}
    for listing in (lex,sem):
        for rank1,idx in enumerate(listing,1):score[idx]=score.get(idx,0)+1/(RRF_K+rank1)
    return sorted(score,key=lambda i:(-score[i],rows[i]['document_id'],rows[i]['chunk_index'])),score
def metrics(order,relevant):
    relevant=set(relevant); ret={}
    for k in (1,3,5):
        hits=sum(chunk_ids[i] in relevant for i in order[:k]); ret[f'precision@{k}']=hits/k; ret[f'recall@{k}']=hits/len(relevant) if relevant else None; ret[f'hit_rate@{k}']=int(hits>0)
    ranks=[rank1 for rank1,i in enumerate(order,1) if chunk_ids[i] in relevant]; ret['mrr']=1/ranks[0] if ranks else 0.0
    return ret
outcomes=[]; qembed=[]
for q in questions:
    allowed_ids=set(q['document_ids']); allowed=np.array([r['document_id'] in allowed_ids for r in rows])
    ts=time.perf_counter(); qtf=vectorizer.transform([q['question']]); tf_scores=(qtf@tfidf.T).toarray().ravel(); tf_elapsed=(time.perf_counter()-ts)*1000
    es=time.perf_counter(); qvec,_=embed_texts([q['question']],allow_download=False); embed_elapsed=(time.perf_counter()-es)*1000; qembed.append(embed_elapsed)
    sem_scores=vectors@qvec[0]
    ts=time.perf_counter(); lex=rank(tf_scores,allowed); lex_elapsed=(time.perf_counter()-ts)*1000
    ts=time.perf_counter(); sem=rank(sem_scores,allowed); sem_elapsed=(time.perf_counter()-ts)*1000
    ts=time.perf_counter(); hybrid,rrf_scores=fuse(lex,sem); fuse_elapsed=(time.perf_counter()-ts)*1000
    configurations={'tfidf':(lex,tf_elapsed+lex_elapsed,tf_scores),'minilm':(sem,embed_elapsed+sem_elapsed,sem_scores),'rrf':(hybrid,tf_elapsed+lex_elapsed+embed_elapsed+sem_elapsed+fuse_elapsed,rrf_scores)}
    methods={}
    for name,(order,elapsed,scores) in configurations.items():
        methods[name]={'metrics':metrics(order,q['relevant']),'latency_ms':round(elapsed,3),'results':[{'rank':pos+1,'chunk_id':rows[i]['chunk_id'],'document_id':rows[i]['document_id'],'title':rows[i]['title'],'page_start':rows[i]['page_start'],'page_end':rows[i]['page_end'],'score':round(float(scores[i]),8 if name=='rrf' else 6),'provisional_relevance':rows[i]['chunk_id'] in q['relevant']} for pos,i in enumerate(order[:5])]}
    outcomes.append({'dataset':q['set'],'question_id':q['id'],'question':q['question'],'answerable':q['answerable'],'document_ids':q['document_ids'],'relevant_chunk_ids':q['relevant'],'query_embedding_ms':round(embed_elapsed,3),'methods':methods})
def aggregate(group):
    qs=[x for x in group if x['answerable']]; result={}
    for name in ('tfidf','minilm','rrf'):
        keys=('precision@1','precision@3','precision@5','recall@1','recall@3','recall@5','hit_rate@1','hit_rate@3','hit_rate@5','mrr')
        m={k:round(statistics.mean(x['methods'][name]['metrics'][k] for x in qs),4) for k in keys}
        times=[x['methods'][name]['latency_ms'] for x in group];m['query_latency_median_ms']=round(statistics.median(times),3);m['query_latency_mean_ms']=round(statistics.mean(times),3)
        result[name]=m
    return result
def subset(name):return [x for x in outcomes if x['dataset']==name]
result={'baseline_dataset_sha256':hashlib.sha256((OUT/'baseline/dataset.json').read_bytes()).hexdigest(),'additional_dataset_sha256':hashlib.sha256((OUT/'additional_questions.json').read_bytes()).hexdigest(),'annotation_status':'provisional; no independent human review','candidate_paper_count':10,'chunk_count':len(rows),'embedding_model':model_version(),'tfidf_configuration':{'max_features':100000,'ngram_range':[1,2],'sublinear_tf':True,'index_build_ms':round(lexical_build_ms,2)},'rrf':{'constant_k':RRF_K,'candidate_list_depth_each':DEPTH,'formula':'sum(1/(k + 1-based_rank)) over lexical and semantic lists; absent candidates contribute zero','tie_break':'document_id ascending, then chunk_index ascending','score_cutoff':'none in this matched top-k experiment'},'latency_note':'Per-query method latency includes single-query MiniLM encoding for MiniLM and RRF; excludes one-time TF-IDF index construction, reported separately.','query_embedding_median_ms':round(statistics.median(qembed),3),'stage8_diagnostic':{'question_count':len(subset('stage8_diagnostic')),'answerable_count':sum(q['answerable'] for q in subset('stage8_diagnostic')),'metrics':aggregate(subset('stage8_diagnostic'))},'stage8_rag_diagnostic':{'question_count':len(subset('stage8_rag_diagnostic')),'answerable_count':sum(q['answerable'] for q in subset('stage8_rag_diagnostic')),'metrics':aggregate(subset('stage8_rag_diagnostic'))},'additional_frozen':{'question_count':len(subset('additional_frozen')),'answerable_count':sum(q['answerable'] for q in subset('additional_frozen')),'metrics':aggregate(subset('additional_frozen'))},'combined':{'question_count':len(outcomes),'answerable_count':sum(q['answerable'] for q in outcomes),'metrics':aggregate(outcomes)},'questions':outcomes}
(OUT/'retrieval_comparison.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
with (OUT/'retrieval_comparison.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.writer(f);w.writerow(['dataset','method','metric','value'])
    for group_name in ('stage8_diagnostic','stage8_rag_diagnostic','additional_frozen','combined'):
        group=result[group_name] if group_name!='combined' else result[group_name]
        for method,values in group['metrics'].items():
            for key,value in values.items():w.writerow([group_name,method,key,value])
print(json.dumps({k:v for k,v in result.items() if k in ('stage8_diagnostic','additional_frozen','combined','tfidf_configuration','query_embedding_median_ms','rrf')},indent=2))
c.close()
