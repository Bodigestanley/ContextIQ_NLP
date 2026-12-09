"""Warm, read-only API latency sampling; does not create analysis jobs."""
import json,statistics,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; URL='http://127.0.0.1:8000'
calls={
 'dashboard_overview':('GET','/api/dashboard/overview',None),
 'semantic_search':('POST','/api/semantic/search',{'query':'How does BERT masked language modeling use context?','top_k':5}),
 'saved_knowledge':('GET','/api/knowledge/runs/9bee0130-48c1-4223-9ae0-c6865aa6287d',None),
 'saved_trends':('GET','/api/trends/runs/88729a58-3734-40b5-962b-137a0dc226ff',None),
 'saved_research_gaps':('GET','/api/research-gaps/runs/4b7a5764-63e6-4b5b-b1bb-a9ab56fbb262',None),
 'saved_comparison':('GET','/api/comparisons/1fd60dc3-84de-4932-be5c-bc74ce3bbfe2',None)}
result={'base_url':URL,'repetitions':5,'warm_sample':True,'read_only_endpoints':True,'samples':{}}
for name,(method,path,payload) in calls.items():
 vals=[];sizes=[];statuses=[]
 for _ in range(5):
  data=json.dumps(payload).encode() if payload else None; req=urllib.request.Request(URL+path,data=data,headers={'Content-Type':'application/json'},method=method)
  start=time.perf_counter()
  try:
   with urllib.request.urlopen(req,timeout=60) as resp: body=resp.read();statuses.append(resp.status)
  except Exception as exc:
   body=b'';statuses.append(type(exc).__name__+': '+str(exc))
  vals.append(round((time.perf_counter()-start)*1000,2));sizes.append(len(body))
 result['samples'][name]={'status':statuses,'elapsed_ms':vals,'median_ms':statistics.median(vals),'mean_ms':round(statistics.mean(vals),2),'response_bytes':sizes}
 print(name,'median_ms',result['samples'][name]['median_ms'],flush=True)
(ROOT/'evaluation/performance_benchmark.json').write_text(json.dumps(result,indent=2),encoding='utf8')
