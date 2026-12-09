"""Review existing Stage 7 saved outputs and create derived, read-only evidence."""
import json,sqlite3,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; db=ROOT/'backend/storage/contextiq.db'; out=ROOT/'evaluation'
c=sqlite3.connect(f'file:{db.as_posix()}?mode=ro',uri=True); c.row_factory=sqlite3.Row; c.execute('pragma query_only=on')
def row(table,run_id): return c.execute(f'select * from {table} where id=?',(run_id,)).fetchone()
def parsed(r,key='result'): return json.loads(r[key] or '{}')
def valid_chunk(e,doc_key='document_id',chunk_key='chunk_id',start_key='page_start',end_key='page_end'):
    x=c.execute('select document_id,page_start,page_end from semantic_chunks where chunk_id=?',(e.get(chunk_key),)).fetchone()
    return bool(x and x['document_id']==e.get(doc_key) and x['page_start']==e.get(start_key) and x['page_end']==e.get(end_key))
kr=row('knowledge_runs','9bee0130-48c1-4223-9ae0-c6865aa6287d'); tr=row('trend_runs','88729a58-3734-40b5-962b-137a0dc226ff'); gr=row('research_gap_runs','4b7a5764-63e6-4b5b-b1bb-a9ab56fbb262')
k,t,g=parsed(kr),parsed(tr),parsed(gr)
knowledge=[]
for concept in k.get('concepts',[])[:20]:
    evs=[e for e in k.get('evidence',[]) if e.get('evidence_id') in concept.get('evidence_ids',[]) ]
    knowledge.append({'concept':concept.get('normalized_name'),'document_frequency':concept.get('document_frequency'),'total_occurrences':concept.get('total_occurrences'),'evidence_count':len(evs),'verified_evidence_count':sum(valid_chunk(e) for e in evs),'review_status':'sampled system output; human semantic relevance review required'})
gap_reviews=[]
for candidate in g.get('candidates',[]):
    evs=[e for e in g.get('evidence',[]) if e.get('evidence_id') in candidate.get('evidence_ids',[])]
    combined=' '.join([candidate.get('title',''),candidate.get('description',''),*(o.get('text','') if isinstance(o,dict) else str(o) for o in candidate.get('supporting_observations',[]))])
    suspicious=any(term in combined.lower() for term in (' ev ','rity,','g is ','…')) or len(combined.strip())<45
    gap_reviews.append({'candidate_id':candidate.get('candidate_id'),'category':candidate.get('category'),'title':candidate.get('title'),'description':candidate.get('description'),'document_ids':candidate.get('related_document_ids',[]),'evidence_refs':[{'document_id':e.get('document_id'),'chunk_id':e.get('chunk_id'),'page_start':e.get('page_start'),'page_end':e.get('page_end'),'verified':valid_chunk(e)} for e in evs], 'text_fragment_or_truncation_flag':suspicious,'scope_note':'selected corpus only; not evidence of global novelty','review_status':'candidate text/evidence inspected; human domain review still required'})
gap_path=out/'research_gap_review.json'; gap_path.write_text(json.dumps({'run_id':gr['id'],'candidate_count':len(gap_reviews),'candidates':gap_reviews},indent=2,ensure_ascii=False),encoding='utf8')
# Saved comparisons: validate each evidence reference and flag claim evidence presence; do not infer claim entailment from link validity.
comparisons=[]
for r in c.execute("select id,document_ids,result from paper_comparisons where status='completed' order by created_at desc"):
    x=json.loads(r['result'] or '{}'); evidence=x.get('evidence',[])
    claims=[]
    for index,cl in enumerate(x.get('claims',[])):
        status='not independently judged; provisional human review required'
        note='Evidence links resolve, but link validity alone does not establish entailment.'
        if r['id']=='1fd60dc3-84de-4932-be5c-bc74ce3bbfe2' and index==0:
            status='unsupported / contradicted by linked evidence (provisional review)'
            note='The claim says both papers use GLUE. Linked Attention Is All You Need passage discusses translation quality and training cost; the BERT passage mentions GLUE. The claim overgeneralizes one source to both.'
        claims.append({'dimension':cl.get('dimension'),'relation':cl.get('relation'),'statement':cl.get('statement'),'evidence_ids':cl.get('evidence_ids',[]),'provisional_support_review':status,'review_note':note})
    comparisons.append({'run_id':r['id'],'document_ids':json.loads(r['document_ids'] or '[]'),'claim_count':len(claims),'evidence_count':len(evidence),'evidence_valid_count':sum(valid_chunk(e,doc_key='document_id',chunk_key='chunk_id',start_key='page_start',end_key='page_end') for e in evidence),'claim_evidence_ids_present':sum(bool(cl.get('evidence_ids')) for cl in claims),'claim_support_status':'manual entailment review required; valid links alone do not demonstrate support','claims':claims})
summary={'read_only':True,'database_counts':{t:c.execute(f'select count(*) from {t}').fetchone()[0] for t in ('documents','nlp_analyses','semantic_chunks','paper_comparisons','knowledge_runs','trend_runs','research_gap_runs')},
 'knowledge':{'run_id':kr['id'],'papers':k.get('papers_analyzed'),'concept_count':k.get('concept_count'),'shared_concept_count':k.get('shared_concept_count'),'unique_concept_count':k.get('unique_concept_count'),'entities_detected':k.get('entity_count'),'entities_returned':k.get('entities_returned'),'evidence_count':len(k.get('evidence',[])),'sampled_first_20':knowledge,'limitation':'concept counts/overlap and labels are algorithm outputs, not validated scientific knowledge; entity false-positive rate unmeasured'},
 'trends':{'run_id':tr['id'],'papers':t.get('papers_analyzed'),'topics':t.get('topic_count'),'topic_model':t.get('topic_model'),'clusters':t.get('cluster_count'),'silhouette':(t.get('clustering') or {}).get('silhouette_score'),'topic_diversity':t.get('topic_diversity'),'mean_top_term_jaccard_overlap':t.get('mean_top_term_jaccard_overlap'),'topic_coverage':t.get('topic_coverage'),'publication_years':t.get('publication_years'),'limitations':t.get('limitations')},
 'research_gaps':{'run_id':gr['id'],'candidate_count':len(gap_reviews),'verified_evidence_refs':sum(e['verified'] for cand in gap_reviews for e in cand['evidence_refs']),'evidence_refs':sum(len(cand['evidence_refs']) for cand in gap_reviews),'fragment_or_truncation_flags':sum(cand['text_fragment_or_truncation_flag'] for cand in gap_reviews),'reviews':gap_reviews},'comparisons':comparisons}
(out/'saved_analysis_review.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
print(json.dumps({'database_counts':summary['database_counts'],'knowledge':{k:v for k,v in summary['knowledge'].items() if k not in ('sampled_first_20',)},'trends':summary['trends'],'gaps':{'count':len(gap_reviews),'verified_evidence_refs':summary['research_gaps']['verified_evidence_refs'],'evidence_refs':summary['research_gaps']['evidence_refs'],'fragment_or_truncation_flags':summary['research_gaps']['fragment_or_truncation_flags']},'comparisons':[{k:v for k,v in x.items() if k not in ('claims',)} for x in comparisons]},indent=2,ensure_ascii=False))
