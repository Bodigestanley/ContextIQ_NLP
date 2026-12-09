import { useMemo, useState } from 'react'
import { useLocation } from 'react-router-dom'
import { Activity, ArrowRight, BookOpen, BrainCircuit, FileText, GitCompareArrows, Lightbulb, MessageSquareText, Network, Search, Sparkles, TrendingUp } from 'lucide-react'
import { DemoNotice, EmptyState, PageIntro, Panel, StatCard } from '../../components/workspace/WorkspaceUI.jsx'
import { showcaseComparison, showcaseDocuments, showcaseInsightMetrics, showcasePassages, showcaseQuestions, showcaseTopics } from '../../data/showcaseData.js'
import '../../styles/showcase.css'

const sections = {
  '/app': ['SHOWCASE OVERVIEW', 'Explore the research workspace', 'A guided tour of ContextIQ using a small, synthetic dataset.'],
  '/app/documents': ['SYNTHETIC LIBRARY', 'Example research documents', 'These fictional records demonstrate document organization. No PDFs are included or uploaded.'],
  '/app/nlp': ['PRECOMPUTED EXAMPLE', 'NLP Analysis', 'A static illustration of the types of outputs available in local mode.'],
  '/app/search': ['LOCAL DEMONSTRATION', 'Semantic Search', 'Filter three synthetic passages in this browser. No embeddings or search API are called.'],
  '/app/assistant': ['PREWRITTEN EXAMPLE', 'AI Research Assistant', 'Explore scripted interface examples. No AI model runs and no source citations are generated.'],
  '/app/compare': ['SYNTHETIC EXAMPLE', 'Paper Comparison', 'A fictional comparison layout for demonstrating the interface; it is not a research result.'],
  '/app/knowledge': ['ILLUSTRATIVE GRAPH', 'Knowledge Discovery', 'Synthetic concept nodes demonstrate the graph presentation only.'],
  '/app/trends': ['SYNTHETIC EXAMPLE', 'Research Trends', 'The bars below are invented UI data, not corpus measurements or scientific trends.'],
  '/app/research-gaps': ['ILLUSTRATIVE CANDIDATES', 'Research Gap Exploration', 'These fictional prompts demonstrate presentation only and do not identify real gaps or novelty.'],
  '/app/gaps': ['ILLUSTRATIVE CANDIDATES', 'Research Gap Exploration', 'These fictional prompts demonstrate presentation only and do not identify real gaps or novelty.'],
  '/app/insights': ['SYNTHETIC DASHBOARD', 'Research Insights', 'All displayed values are sample UI data, not findings from uploaded papers.'],
  '/app/settings': ['SHOWCASE SETTINGS', 'Read-only configuration', 'The public demonstration has no connected account, database, local model, or backend.'],
}

function Overview() {
  return <>
    <div className="showcase-stats">{showcaseInsightMetrics.map((item, index) => <StatCard key={item.label} label={item.label} value={item.value} footnote="synthetic showcase value" Icon={[FileText, Network, BookOpen][index]}/>)}</div>
    <Panel title="Explore the workspace" subtitle="Choose a module from the navigation. Each module uses safe synthetic examples.">
      <div className="showcase-link-grid">{[['NLP Analysis','/app/nlp',Activity],['Semantic Search','/app/search',Search],['AI Assistant','/app/assistant',MessageSquareText],['Paper Comparison','/app/compare',GitCompareArrows],['Knowledge Discovery','/app/knowledge',Network],['Research Trends','/app/trends',TrendingUp],['Research Gaps','/app/research-gaps',Lightbulb],['Research Insights','/app/insights',BrainCircuit]].map(([name,path,Icon])=><a className="showcase-link-card" href={path} key={path}><Icon size={17}/><b>{name}</b><ArrowRight size={14}/></a>)}</div>
    </Panel>
  </>
}

function Documents() {
  return <Panel title="Synthetic sample records" subtitle="No real papers, PDFs, or user data are present in this showcase.">
    <div className="showcase-doc-list">{showcaseDocuments.map(doc=><article key={doc.id}><FileText size={18}/><div><b>{doc.title}</b><small>{doc.id} · {doc.area} · {doc.pages} sample pages</small></div><span>EXAMPLE</span></article>)}</div>
    <button className="showcase-disabled" type="button" disabled>Upload disabled in public showcase</button>
  </Panel>
}

function NLP() {
  return <div className="showcase-two-col">
    <Panel title="Example document" subtitle="Synthetic Study: Adaptive Methods in Example Systems"><p className="showcase-excerpt">Synthetic abstract: this fictional study describes a toy adaptive controller and a simulated service queue.</p><p className="showcase-muted">No real document was parsed. These values are static demonstration data.</p></Panel>
    <Panel title="Example extracted terms" subtitle="Precomputed sample, not a running analysis"><div className="showcase-tags">{['adaptive controller','simulated queue','example system','toy evaluation','fictional service'].map(item=><span key={item}>{item}</span>)}</div><div className="showcase-bars">{[['adaptive',82],['controller',66],['simulated',49],['service',34]].map(([label,value])=><div key={label}><span>{label}</span><i><b style={{width:`${value}%`}}/></i><small>{value}</small></div>)}</div></Panel>
  </div>
}

function SearchDemo() {
  const [query,setQuery]=useState('adaptive')
  const matches=useMemo(()=>showcasePassages.filter(item=>`${item.paper} ${item.text}`.toLowerCase().includes(query.toLowerCase())),[query])
  return <Panel title="Search synthetic passage examples" subtitle="Filtering runs locally in your browser; relevance values and passages are synthetic.">
    <label className="showcase-search"><Search size={16}/><input value={query} onChange={event=>setQuery(event.target.value)} aria-label="Search synthetic passages" placeholder="Search sample text"/></label>
    <div className="showcase-results">{matches.length?matches.map((item,index)=><article key={item.paper}><div><b>{item.paper}</b><span>SYNTHETIC · SAMPLE PAGE {item.page} · EXAMPLE {index+1}</span></div><p>{item.text}</p></article>):<EmptyState Icon={Search} title="No sample passages match" text="Try a word such as adaptive, model, privacy, or simulated."/>}</div>
  </Panel>
}

function AssistantDemo() {
  const [answer,setAnswer]=useState(null)
  return <Panel title="Scripted assistant examples" subtitle="Select a prompt to reveal a prewritten response. Nothing is sent to an AI model.">
    <div className="showcase-prompts">{showcaseQuestions.map(item=><button type="button" key={item.question} onClick={()=>setAnswer(item)}>{item.question}<ArrowRight size={14}/></button>)}</div>
    {answer&&<div className="showcase-scripted-answer"><span><Sparkles size={14}/> PREWRITTEN SHOWCASE RESPONSE</span><p>{answer.answer}</p><small>No citation is attached because this response was not retrieved from a source.</small></div>}
  </Panel>
}

function Comparison() {
  return <Panel title="Synthetic Paper A vs. Paper B" subtitle="Illustrative comparison fields; neither side refers to an actual research paper.">
    <div className="showcase-comparison-head"><b>Synthetic Example A</b><b>Fictional Example B</b></div>
    <div className="showcase-comparison">{showcaseComparison.map(row=><article key={row.label}><b>{row.label}</b><span>{row.left}</span><span>{row.right}</span></article>)}</div>
  </Panel>
}

function GraphDemo() {
  return <Panel title="Example concept map" subtitle="Synthetic nodes are positioned for visual demonstration; no relationship was extracted from papers.">
    <div className="showcase-graph"><svg viewBox="0 0 620 260" aria-hidden="true"><path d="M310 130 145 65M310 130 475 65M310 130 145 195M310 130 475 195"/></svg><div className="showcase-node center">Synthetic<br/>corpus</div><div className="showcase-node n1">Adaptive methods</div><div className="showcase-node n2">Model examples</div><div className="showcase-node n3">Privacy patterns</div><div className="showcase-node n4">Toy evaluation</div></div>
  </Panel>
}

function Trends() {
  return <Panel title="Illustrative topic bars" subtitle="Synthetic sample weights. They are not calculated from papers or time-series data.">
    <div className="showcase-trends">{showcaseTopics.map(item=><article key={item.name}><span>{item.name}</span><i><b style={{width:`${item.value}%`}}/></i><strong>{item.value}</strong><small>SAMPLE</small></article>)}</div>
  </Panel>
}

function Gaps() {
  return <div className="showcase-two-col"><Panel title="Fictional exploration prompt A" subtitle="Not derived from a literature review"><p className="showcase-excerpt">How might a toy adaptive controller be evaluated under two simulated queue patterns?</p><div className="showcase-warning">Synthetic prompt only · not a claim that a research gap exists</div></Panel><Panel title="Fictional exploration prompt B" subtitle="Not a novelty assessment"><p className="showcase-excerpt">What privacy options could be illustrated in a fictional telemetry-sharing example?</p><div className="showcase-warning">Synthetic prompt only · expert review and real evidence are absent</div></Panel></div>
}

function Insights() {
  return <div className="showcase-two-col"><Panel title="Sample workspace totals" subtitle="Synthetic demonstration values">{showcaseInsightMetrics.map(item=><div className="showcase-metric-row" key={item.label}><span>{item.label}</span><b>{item.value}</b></div>)}</Panel><Panel title="Sample topic distribution" subtitle="Illustrative bars; no document-derived insight"><div className="showcase-trends">{showcaseTopics.slice(0,3).map(item=><article key={item.name}><span>{item.name}</span><i><b style={{width:`${item.value}%`}}/></i><strong>{item.value}</strong><small>SAMPLE</small></article>)}</div></Panel></div>
}

export default function ShowcasePage() {
  const {pathname}=useLocation()
  const [eyebrow,title,description]=sections[pathname] || sections['/app']
  let content
  if(pathname==='/app/documents') content=<Documents/>
  else if(pathname==='/app/nlp') content=<NLP/>
  else if(pathname==='/app/search') content=<SearchDemo/>
  else if(pathname==='/app/assistant') content=<AssistantDemo/>
  else if(pathname==='/app/compare') content=<Comparison/>
  else if(pathname==='/app/knowledge') content=<GraphDemo/>
  else if(pathname==='/app/trends') content=<Trends/>
  else if(pathname==='/app/research-gaps'||pathname==='/app/gaps') content=<Gaps/>
  else if(pathname==='/app/insights') content=<Insights/>
  else if(pathname==='/app/settings') content=<Panel title="Execution mode" subtitle="This static public demo is isolated from the local application."><div className="showcase-mode-details"><span>Mode</span><b>Read-only showcase</b><span>Backend / database</span><b>Not connected</b><span>AI model</span><b>Not connected</b><span>Mutation endpoints</span><b>Disabled</b></div></Panel>
  else content=<Overview/>

  return <div className="showcase-page"><PageIntro eyebrow={eyebrow} title={title} description={description}/><DemoNotice>DEMONSTRATION DATA ONLY · Synthetic, prewritten and precomputed interface examples. No live document analysis or AI generation.</DemoNotice>{content}</div>
}
