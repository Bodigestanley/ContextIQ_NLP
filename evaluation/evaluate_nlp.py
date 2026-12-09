import json,re,sqlite3
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];db=ROOT/'backend/storage/contextiq.db';out=ROOT/'evaluation'
c=sqlite3.connect(f'file:{db.as_posix()}?mode=ro',uri=True);c.row_factory=sqlite3.Row;c.execute('pragma query_only=on')
def norm(s):return re.sub(r'[^a-z0-9]+',' ',s.lower()).strip()
records=[];available=0
for r in c.execute("select d.id,d.title,d.metadata_json,n.keywords,n.entities from documents d join nlp_analyses n on n.document_id=d.id where d.id!='d3464cd0-9b93-4f1c-82e1-64cc6d78d221'"):
 meta=json.loads(r['metadata_json'] or '{}'); raw=meta.get('keywords') or ''; gold=[s.strip() for s in re.split(r'[;,]',raw) if s.strip()]; predicted=json.loads(r['keywords'] or '[]'); top=[x.get('term','') for x in predicted[:20]]
 if gold: available+=1; g={norm(x) for x in gold}; p={norm(x) for x in top}; match=g&p; precision=len(match)/len(p) if p else 0; recall=len(match)/len(g) if g else 0; f1=2*precision*recall/(precision+recall) if precision+recall else 0
 else:match=set();precision=recall=f1=None
 es=json.loads(r['entities'] or '[]'); records.append({'document_id':r['id'],'title':r['title'],'author_keyword_count':len(gold),'author_keywords':gold,'nlp_top20_keyword_terms':top,'exact_normalized_overlap':[x for x in gold if norm(x) in match],'metadata_keyword_precision_at_20':precision,'metadata_keyword_recall':recall,'metadata_keyword_f1':f1,'top_entities_sample':[{'text':e.get('text'),'label':e.get('label'),'count':e.get('count')} for e in es[:8]]})
scored=[x for x in records if x['metadata_keyword_f1'] is not None]
result={'keyword_reference':'PDF metadata keyword strings; incomplete/noisy author or publisher metadata, not an exhaustive gold standard','documents_with_metadata_keywords':available,'research_documents':len(records),'mean_metadata_keyword_precision_at_20':sum(x['metadata_keyword_precision_at_20'] for x in scored)/len(scored) if scored else None,'mean_metadata_keyword_recall':sum(x['metadata_keyword_recall'] for x in scored)/len(scored) if scored else None,'mean_metadata_keyword_f1':sum(x['metadata_keyword_f1'] for x in scored)/len(scored) if scored else None,'ner_quantitative_metrics':None,'ner_reason':'No independent span-level and category-level human gold annotations exist. Aggregated entities do not preserve exact spans; quantitative NER precision/recall would be invalid. Qualitative examples show acronym/category errors.','per_document':records}
(out/'nlp_evaluation.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
print(json.dumps({k:v for k,v in result.items() if k!='per_document'},indent=2))
