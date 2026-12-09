import { BookOpen, BrainCircuit, Network, Sparkles, TrendingUp } from 'lucide-react'
import { CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis, BarChart, Bar } from 'recharts'
import { ActivityChart, TopicChart } from '../../components/charts/WorkspaceCharts.jsx'
import { keywordData } from '../../data/demoData.js'
import { DemoNotice, EmptyState, PageIntro, Panel } from '../../components/workspace/WorkspaceUI.jsx'

const categories = [{ name: 'AI', value: 35, color: '#6f88ff' }, { name: 'NLP', value: 25, color: '#35c9dc' }, { name: 'ML', value: 22, color: '#ae83ff' }, { name: 'Other', value: 18, color: '#59647e' }]

function RelationshipMap() {
  return <div className="relationship-map"><svg viewBox="0 0 540 260" role="img" aria-label="Illustrative topic relationship diagram"><g className="map-links"><path d="M270 126 144 67M270 126 390 55M270 126 116 180M270 126 416 182M270 126 270 34M270 126 270 220M144 67 82 113M390 55 454 103M116 180 190 218M416 182 355 218"/><path d="M144 67 270 34M390 55 270 34M116 180 82 113M416 182 454 103" className="map-links-soft"/></g></svg><div className="map-node node-center"><BrainCircuit size={17}/><b>Sample<br/>topics</b></div><div className="map-node node-transformer"><span/>Transformers</div><div className="map-node node-retrieval"><span/>Retrieval</div><div className="map-node node-embedding"><span/>Embeddings</div><div className="map-node node-knowledge"><span/>Knowledge graphs</div><div className="map-node node-semantics"><span/>Semantics</div><div className="map-node node-prompt"><span/>Prompt tuning</div><div className="map-node node-search"><span/>Search</div><div className="map-node node-language"><span/>Language models</div><small className="map-caption">ILLUSTRATIVE TOPIC RELATIONSHIPS</small></div>
}

export default function InsightsPage() {
  return <div className="insights-page">
    <PageIntro eyebrow="PATTERNS ACROSS THE LITERATURE" title="Research Insights" description="Review sample visualizations while document-derived insight features remain pending."/>
    <DemoNotice>Every chart on this page uses illustrative sample data. None of these values or relationships comes from your uploaded documents.</DemoNotice>
    <Panel title="Document-derived insights" subtitle="No cross-document insight analysis is implemented yet">
      <EmptyState Icon={BookOpen} title="No document-derived insights available" text="Uploaded documents are not used to generate research trends, topic relationships, or research gaps here. Local per-document NLP results remain available on the NLP Analysis page."/>
    </Panel>
    <div className="insights-top-grid">
      <Panel title="Research topic distribution · SAMPLE" subtitle="Illustrative sample topic mix"><TopicChart/></Panel>
      <Panel title="Keyword trends · SAMPLE" subtitle="Illustrative mentions across the sample collection"><div className="keyword-trend-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={keywordData} margin={{ top: 8, right: 10, left: -14, bottom: 0 }}><CartesianGrid stroke="#24314a" strokeDasharray="3 5" vertical={false}/><XAxis dataKey="name" tickLine={false} axisLine={false} tick={{ fill: '#8390a9', fontSize: 9 }} interval={0} angle={-12} textAnchor="end" height={45}/><YAxis tickLine={false} axisLine={false} tick={{ fill: '#8390a9', fontSize: 9 }}/><Tooltip contentStyle={{ background: '#101a2c', border: '1px solid #263653', borderRadius: 8, color: '#eaf0ff', fontSize: 11 }}/><Bar dataKey="count" name="Illustrative sample frequency" fill="#36c7dc" radius={[4, 4, 0, 0]}/></BarChart></ResponsiveContainer></div></Panel>
      <Panel title="Document categories · SAMPLE" subtitle="Illustrative sample collection profile"><div className="category-donut"><div className="category-chart"><ResponsiveContainer width="100%" height={190}><PieChart><Pie data={categories} dataKey="value" innerRadius="64%" outerRadius="88%" paddingAngle={3} stroke="none">{categories.map(category => <Cell key={category.name} fill={category.color}/>)}</Pie><Tooltip contentStyle={{ background: '#101a2c', border: '1px solid #263653', borderRadius: 8, color: '#eaf0ff', fontSize: 11 }}/></PieChart></ResponsiveContainer><div className="category-center"><b>24</b><span>sample papers</span></div></div><div className="topic-legend">{categories.map(category => <div key={category.name}><i style={{ background: category.color }}/><span>{category.name}</span><b>{category.value}%</b></div>)}</div></div></Panel>
    </div>
    <div className="insights-bottom-grid">
      <Panel title="Topic relationships · SAMPLE" subtitle="Illustrative connections, not learned from uploaded documents"><RelationshipMap/></Panel>
      <Panel title="Research timeline · SAMPLE" subtitle="Illustrative sample activity over the last seven days"><div className="insight-timeline"><div className="chart-label-row"><span>SAMPLE DOCUMENT ACTIVITY</span><span className="chart-demo-pill">SAMPLE</span></div><ActivityChart/><div className="timeline-insight"><span><TrendingUp size={15}/></span><p><b>Illustrative sample activity</b><small>This timeline is not based on your uploads.</small></p></div></div></Panel>
    </div>
    <Panel title="Research gap analysis" subtitle="Pending actual implementation"><EmptyState Icon={Network} title="Research gap analysis is pending" text="ContextIQ does not currently identify or report research gaps from uploaded documents."/></Panel>
    <div className="gap-disclaimer"><Sparkles size={14}/> Sample visualizations above are for UI demonstration only and must not be interpreted as findings from your library.</div>
  </div>
}
