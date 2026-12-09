"""Create simple SVG charts and consolidated CSV from measured JSON artifacts."""
import csv,json,html
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'evaluation'
r=json.loads((D/'retrieval_results.json').read_text(encoding='utf8'))
s=json.loads((D/'saved_analysis_review.json').read_text(encoding='utf8'))
n=json.loads((D/'nlp_evaluation.json').read_text(encoding='utf8'))
def bar_chart(title,labels,values,filename,unit=''):
    width,height=860,max(180,95+len(labels)*42); left=260; right=95; plot=width-left-right; maxval=max(values or [1]) or 1
    pieces=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">','<rect width="100%" height="100%" fill="#fff"/>',f'<text x="24" y="35" font-family="Arial" font-size="20" font-weight="bold">{html.escape(title)}</text>']
    for i,(label,value) in enumerate(zip(labels,values)):
        y=67+i*42; w=max(0,value/maxval*plot)
        pieces += [f'<text x="{left-10}" y="{y+18}" text-anchor="end" font-family="Arial" font-size="13">{html.escape(str(label))}</text>',f'<rect x="{left}" y="{y}" width="{w:.2f}" height="24" rx="3" fill="#2563eb"/>',f'<text x="{left+w+8:.2f}" y="{y+18}" font-family="Arial" font-size="13">{value:.3f}{html.escape(unit)}</text>']
    pieces.append('</svg>');(D/filename).write_text('\n'.join(pieces),encoding='utf8')
bar_chart('Retrieval quality at K=5 (17 answerable queries; provisional labels)', ['TF-IDF precision@5','TF-IDF recall@5','TF-IDF hit rate@5','MiniLM precision@5','MiniLM recall@5','MiniLM hit rate@5'],[r['aggregate'][m][key] for m in ['tfidf','minilm'] for key in ['precision_at_5','recall_at_5','hit_rate_at_5']],'retrieval_quality.svg')
topics=s['trends'].get('topic_coverage') or {}; by_topic=[]
# Read the actual saved trend result's topic names / prevalence from the full-corpus run represented in review JSON is not expanded there.
try:
 import sqlite3
 c=sqlite3.connect(f"file:{(ROOT/'backend/storage/contextiq.db').as_posix()}?mode=ro",uri=True);c.row_factory=sqlite3.Row
 row=c.execute('select result from trend_runs where id=?',(s['trends']['run_id'],)).fetchone(); tr=json.loads(row['result'])
 for x in tr.get('topics',[]): by_topic.append((x.get('label',x.get('topic_id')),x.get('document_prevalence',0)))
except Exception: by_topic=[]
if by_topic:bar_chart('Documents associated with each corpus topic (descriptive only)',[x[0] for x in by_topic],[x[1] for x in by_topic],'topic_coverage.svg',' papers')
rag_path=D/'rag_results.json'
if rag_path.exists():
 rag=json.loads(rag_path.read_text(encoding='utf8')).get('results',[])
 if rag:bar_chart('Real Qwen request duration (local CPU; measured)',[x['id'] for x in rag],[x.get('request_elapsed_ms',0) for x in rag],'rag_duration.svg',' ms')
rows=[('retrieval','TF-IDF','precision@5',r['aggregate']['tfidf']['precision_at_5']),('retrieval','TF-IDF','recall@5',r['aggregate']['tfidf']['recall_at_5']),('retrieval','TF-IDF','hit_rate@5',r['aggregate']['tfidf']['hit_rate_at_5']),('retrieval','MiniLM','precision@5',r['aggregate']['minilm']['precision_at_5']),('retrieval','MiniLM','recall@5',r['aggregate']['minilm']['recall_at_5']),('retrieval','MiniLM','hit_rate@5',r['aggregate']['minilm']['hit_rate_at_5']),('topic_model','NMF','silhouette',s['trends'].get('silhouette')),('topic_model','NMF','topic_count',s['trends'].get('topics')),('research_gaps','saved run','verified_evidence_refs',s['research_gaps']['verified_evidence_refs']),('NLP keywords','metadata reference','mean F1@20',n['mean_metadata_keyword_f1'])]
with (D/'metrics.csv').open('w',newline='',encoding='utf8') as f:
 w=csv.writer(f);w.writerow(['evaluation_area','system_or_reference','metric','value']);w.writerows(rows)
if rag_path.exists():
 rag=json.loads(rag_path.read_text(encoding='utf8')).get('results',[])
 summary={'real_qwen_request_count':len(rag),'http_200_count':sum(x.get('http_status')==200 for x in rag),'validated_response_count':sum(x.get('grounding_status')=='citation_links_validated' for x in rag),'insufficient_evidence_count':sum(x.get('grounding_status')=='insufficient_evidence' for x in rag),'unsupported_question_count':sum(not x.get('expected_answerable',False) for x in rag),'unsupported_abstention_count':sum(not x.get('expected_answerable',False) and x.get('insufficient_evidence') is True for x in rag),'mean_generation_ms':round(sum(x.get('generation_time_ms') or 0 for x in rag)/len(rag),2) if rag else None,'per_request':[{k:x.get(k) for k in ('id','http_status','request_elapsed_ms','retrieval_time_ms','generation_time_ms','grounding_status','insufficient_evidence','citation_count')} for x in rag]}
 (D/'rag_metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
allmetrics={'dataset_sha256':r['dataset_sha256'],'retrieval':r['aggregate'],'nlp_keywords':{k:n.get(k) for k in ('documents_with_metadata_keywords','research_documents','mean_metadata_keyword_precision_at_20','mean_metadata_keyword_recall','mean_metadata_keyword_f1')},'nlp_ner':{'metrics':None,'reason':n['ner_reason']},'saved_topics':{k:s['trends'].get(k) for k in ('topics','clusters','silhouette','topic_diversity','mean_top_term_jaccard_overlap','topic_coverage')},'knowledge':{k:s['knowledge'].get(k) for k in ('papers','concept_count','shared_concept_count','unique_concept_count','entities_detected','entities_returned','evidence_count')},'research_gaps':{k:s['research_gaps'].get(k) for k in ('candidate_count','verified_evidence_refs','evidence_refs','fragment_or_truncation_flags')}}
if rag_path.exists() and (D/'rag_metrics.json').exists():allmetrics['real_qwen']=json.loads((D/'rag_metrics.json').read_text(encoding='utf8'))
if (D/'performance_benchmark.json').exists():allmetrics['warm_api_performance']={k:{'median_ms':v['median_ms'],'mean_ms':v['mean_ms'],'all_http_200':all(x==200 for x in v['status'])} for k,v in json.loads((D/'performance_benchmark.json').read_text(encoding='utf8'))['samples'].items()}
(D/'consolidated_metrics.json').write_text(json.dumps(allmetrics,indent=2,ensure_ascii=False),encoding='utf8')
print('Wrote metrics.csv, consolidated_metrics.json, retrieval_quality.svg'+(', topic_coverage.svg' if by_topic else '')+(', rag_duration.svg and rag_metrics.json' if rag_path.exists() else ''))
