import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import { Activity, ArrowRight, BookOpenText, Bot, BrainCircuit, CheckCircle2, CircleHelp, Clock3, FileSearch, FileText, GitCompareArrows, Layers3, Lightbulb, LoaderCircle, Microscope, Network, RefreshCw, Search, Sparkles, TrendingUp, Upload } from 'lucide-react'
import { apiErrorMessage, dashboardApi } from '../../services/documentsApi.js'
import { EmptyState, PageIntro, Panel, StatCard, StatusBadge } from '../../components/workspace/WorkspaceUI.jsx'
import '../../styles/dashboard.css'

const COLORS = ['#748aff', '#51c8c1', '#bd84eb', '#e2a362', '#e27e93', '#77bd8f', '#d6d05f', '#6eacd4', '#d179bd', '#91a58b']
const fmt = value => Number(value || 0).toLocaleString()
const percent = value => Number.isFinite(Number(value)) ? `${Number(value).toFixed(1)}%` : '—'
const dateTime = value => value ? new Date(value).toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }) : '—'
const paperLink = title => `/app/documents?search=${encodeURIComponent(title || '')}`

function ChartTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  return <div className="dashboard-tooltip"><b>{label || payload[0]?.payload?.label || payload[0]?.payload?.title}</b>{payload.map((item, index) => <span key={index}>{item.name || item.dataKey}: {typeof item.value === 'number' ? item.value.toLocaleString() : item.value}</span>)}</div>
}

function PanelLink({ to, children }) { return <Link className="ws-panel-link" to={to}>{children}<ArrowRight size={14}/></Link> }

function LoadingDashboard() {
  return <div className="dashboard-loading" role="status" aria-live="polite"><LoaderCircle size={20}/>Loading saved corpus statistics and compatible analyses…</div>
}

function SimilarityHeatmap({ matrix, categoryFilter, categoryById }) {
  const rows = matrix?.papers || []
  const selected = rows.map((paper, index) => ({ paper, index })).filter(({ paper }) => categoryFilter === 'all' || categoryById[paper.document_id] === categoryFilter)
  if (!selected.length || !matrix?.available_papers) return <EmptyState Icon={Layers3} title="No compatible paper vectors" text="Current indexed vectors are required to compute the similarity matrix."/>
  return <div className="dashboard-heatmap-scroll"><table className="dashboard-heatmap" aria-label="Paper to paper cosine similarity heatmap"><thead><tr><th scope="col">Paper</th>{selected.map(({ paper }) => <th scope="col" key={paper.document_id} title={paper.title}><span>{paper.title}</span></th>)}</tr></thead><tbody>{selected.map(({ paper: rowPaper, index: rowIndex }) => <tr key={rowPaper.document_id}><th scope="row"><Link to={paperLink(rowPaper.title)} title={rowPaper.title}>{rowPaper.title}</Link></th>{selected.map(({ paper: colPaper, index: colIndex }) => {
    const value = matrix.values?.[rowIndex]?.[colIndex]
    const shade = value == null ? 0 : Math.max(0.08, Math.min(0.7, Math.abs(value) * 0.68))
    return <td key={colPaper.document_id} title={`${rowPaper.title} × ${colPaper.title}: ${value == null ? 'unavailable' : value.toFixed(4)}`} style={{ background: value == null ? '#161e2b' : `rgba(93, 133, 255, ${shade})` }} aria-label={value == null ? 'Similarity unavailable' : `Cosine similarity ${value.toFixed(4)}`}>{value == null ? '—' : value.toFixed(2)}</td>
  })}</tr>)}</tbody></table><p className="dashboard-chart-note">{matrix.available_papers} papers with compatible vectors · cosine similarity is a computational indicator, not scientific agreement. {matrix.omitted_papers ? `${matrix.omitted_papers} papers omitted to keep the matrix bounded.` : ''}</p></div>
}

function QuickActions() {
  const actions = [
    ['Upload research paper', 'Add a PDF to your library', '/app/documents', Upload],
    ['Analyze documents', 'Inspect saved NLP results', '/app/nlp', BrainCircuit],
    ['Semantic search', 'Retrieve source passages', '/app/search', Search],
    ['Ask research assistant', 'Ask about indexed papers', '/app/assistant', Bot],
    ['Compare papers', 'Open actual comparison runs', '/app/compare', GitCompareArrows],
    ['Discover knowledge', 'Explore concepts and relations', '/app/knowledge', Network],
    ['Explore research trends', 'View corpus topics and clusters', '/app/trends', TrendingUp],
    ['Review research-gap candidates', 'Inspect source-linked hypotheses', '/app/research-gaps', Microscope],
  ]
  return <div className="dashboard-quick-actions">{actions.map(([label, help, to, Icon]) => <Link to={to} key={to}><i><Icon size={15}/></i><span><b>{label}</b><small>{help}</small></span><ArrowRight size={14}/></Link>)}</div>
}

function RunState({ section, route }) {
  return <EmptyState Icon={CircleHelp} title={`No compatible full-corpus ${section} run`} text="A saved run may exist for a subset or older source snapshot. It is not mixed into corpus-wide dashboard metrics." action={<Link className="ws-button ws-button-ghost" to={route}>Open {section} workspace <ArrowRight size={14}/></Link>}/>
}

export default function OverviewPage() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [category, setCategory] = useState('all')
  const [retry, setRetry] = useState(0)
  const navigate = useNavigate()

  const load = useCallback(async () => {
    setLoading(true); setError('')
    try { setData(await dashboardApi.overview({ matrix_limit: 20, activity_limit: 24 })) }
    catch (failure) { setError(apiErrorMessage(failure)) }
    finally { setLoading(false) }
  }, [retry])
  useEffect(() => { load() }, [load])

  const corpus = data?.corpus
  const stats = corpus?.statistics || {}
  const analysis = data?.analyses
  const docs = corpus?.semantic_chunks_by_paper || []
  const categoryById = useMemo(() => Object.fromEntries([
    ...(corpus?.paper_categories || []),
    ...(analysis?.similarity_matrix?.papers || []),
    ...(analysis?.trends?.projection?.points || []),
    ...docs,
  ].map(item => [item.document_id, item.category || 'Unlabeled'])), [corpus?.paper_categories, analysis?.similarity_matrix?.papers, analysis?.trends?.projection?.points, docs])
  const categories = corpus?.stored_category_composition || []
  const visiblePages = useMemo(() => (corpus?.page_count_distribution || []).filter(bucket => category === 'all' || bucket.document_ids.some(id => categoryById[id] === category)), [corpus?.page_count_distribution, category, categoryById])
  const visibleChunks = useMemo(() => docs.filter(item => category === 'all' || categoryById[item.document_id] === category).slice(0, 12), [docs, category, categoryById])
  const projection = analysis?.trends?.projection
  const visiblePoints = useMemo(() => (projection?.points || []).filter(item => category === 'all' || categoryById[item.document_id] === category), [projection?.points, category, categoryById])

  const metrics = [
    ['Uploaded documents', stats.total_uploaded_documents, FileText, 'All saved PDFs, including non-research documents', 'blue'],
    ['Eligible research papers', stats.eligible_research_papers, BookOpenText, `${stats.indexed_research_papers || 0} with current semantic indexes`, 'cyan'],
    ['Latest completed NLP analyses', stats.latest_completed_nlp_analysis_documents ?? stats.completed_nlp_analysis_records_all_documents, BrainCircuit, `${stats.completed_nlp_research_papers || 0} eligible papers · prior pipeline versions are retained`, 'violet'],
    ['Extracted research pages', stats.research_page_total, FileSearch, 'Eligible papers only', 'green'],
    ['Research semantic chunks', stats.research_semantic_chunk_total, Layers3, 'Current indexed chunks · no re-embedding', 'blue'],
    ['Completed comparisons', stats.completed_comparison_runs, GitCompareArrows, 'Successful real-paper comparison runs', 'cyan'],
    ['Completed knowledge runs', stats.completed_knowledge_runs, Network, 'Successful saved runs, any scope', 'violet'],
    ['Completed trend / gap runs', `${fmt(stats.completed_trend_runs)} / ${fmt(stats.completed_research_gap_runs)}`, TrendingUp, 'Successful saved runs, any scope', 'green'],
  ]

  if (loading && !data) return <div className="overview-page dashboard-page"><LoadingDashboard/></div>
  if (error && !data) return <div className="overview-page dashboard-page"><div className="ws-backend-error" role="alert"><span><Activity size={17}/></span><div><b>Research dashboard could not load.</b><p>{error}</p></div><button className="ws-button ws-button-ghost" onClick={() => setRetry(value => value + 1)}><RefreshCw size={14}/> Retry</button></div></div>

  const processing = corpus?.processing?.documents || {}
  const processingData = Object.entries(processing).map(([name, value]) => ({ name: name.replaceAll('_', ' '), value }))
  const topicData = analysis?.trends?.topics || []
  const yearData = analysis?.trends?.publication_years?.distribution || []
  const gapData = analysis?.research_gaps

  return <div className="overview-page dashboard-page">
    <PageIntro eyebrow="LIVE CORPUS · SAVED ANALYSES" title="Research Intelligence Dashboard" description="A read-only view of your documents, stored analysis runs, paper relationships, topics, and source-linked candidate gaps." actions={<><button type="button" className="ws-button ws-button-ghost" onClick={() => setRetry(value => value + 1)} disabled={loading}><RefreshCw size={14} className={loading ? 'dashboard-spin' : ''}/> Refresh</button><Link className="ws-button ws-button-primary" to="/app/documents"><Upload size={14}/> Upload paper</Link></>}/>
    {error && <div className="dashboard-inline-warning" role="status">Refresh failed; showing the last loaded snapshot. {error}</div>}
    <div className="dashboard-data-note"><CheckCircle2 size={15}/><span>Read-only snapshot from SQLite and current saved analyses. Research-specific totals exclude the CV/résumé; total uploads include it. Existing embeddings are reused.</span><small>Updated {dateTime(data.generated_at)}</small></div>

    <section className="dashboard-metrics" aria-label="Research corpus metrics">{metrics.map(([label, value, Icon, note, tone]) => <StatCard key={label} label={label} value={value ?? '—'} Icon={Icon} footnote={note} tone={tone}/>)}</section>

    <div className="dashboard-filter-row"><label>Filter per-paper charts by stored upload category<select value={category} onChange={event => setCategory(event.target.value)}><option value="all">All eligible papers</option>{categories.map(item => <option key={item.label} value={item.label}>{item.label} ({item.paper_count})</option>)}</select></label><span>{corpus?.paper_category_index_truncated ? 'Category filter metadata is capped at 500 papers. ' : ''}Filter applies to per-paper charts only; saved runs below retain their recorded scope.</span></div>

    <div className="dashboard-grid dashboard-grid-two">
      <Panel title="Document processing" subtitle="Actual stored document statuses · all uploads">{processingData.length ? <><div className="dashboard-chart"><ResponsiveContainer width="100%" height={230}><BarChart data={processingData} margin={{ top: 12, right: 15, left: 0, bottom: 4 }}><CartesianGrid stroke="#24314a" strokeDasharray="3 5" vertical={false}/><XAxis dataKey="name" tick={{ fill: '#91a0b7', fontSize: 10 }} interval={0}/><YAxis allowDecimals={false} tick={{ fill: '#91a0b7', fontSize: 10 }}/><Tooltip content={<ChartTooltip/>}/><Bar dataKey="value" name="Documents" fill="#748aff" radius={[4, 4, 0, 0]}>{processingData.map((item, index) => <Cell key={item.name} fill={item.name === 'failed' ? '#dc7b83' : COLORS[index % COLORS.length]}/>)}</Bar></BarChart></ResponsiveContainer></div><p className="dashboard-chart-note">Eligible: {fmt(stats.eligible_research_papers)} · incomplete or unindexed non-CV documents: {fmt(corpus?.processing?.research_papers?.incomplete_or_unindexed)} · excluded CV/résumé: {fmt(corpus?.processing?.research_papers?.cv_or_resume_excluded)}.</p></> : <EmptyState Icon={FileText} title="No uploaded documents" text="Upload a PDF to begin tracking extraction and analysis status." action={<Link className="ws-button ws-button-primary" to="/app/documents"><Upload size={14}/> Upload paper</Link>}/>}</Panel>
      <Panel title="Research corpus composition" subtitle="Counts use categories saved on document records">{categories.length ? <><div className="dashboard-chart dashboard-chart-with-legend"><ResponsiveContainer width="100%" height={230}><PieChart><Pie data={categories} dataKey="paper_count" nameKey="label" innerRadius="54%" outerRadius="78%" paddingAngle={2} stroke="none">{categories.map((item, index) => <Cell key={item.label} fill={COLORS[index % COLORS.length]}/>)}</Pie><Tooltip content={<ChartTooltip/>}/></PieChart></ResponsiveContainer><div className="dashboard-chart-legend">{categories.slice(0, 10).map((item, index) => <div key={item.label}><i style={{ background: COLORS[index % COLORS.length] }}/><span>{item.label}</span><b>{item.paper_count}</b></div>)}</div></div><p className="dashboard-chart-note">These are stored upload labels, not independently verified research domains.</p></> : <EmptyState Icon={BookOpenText} title="No research papers in the corpus" text="Upload and process a research paper to see its stored category."/>}</Panel>
    </div>

    <div className="dashboard-grid dashboard-grid-two">
      <Panel title="Page-count distribution" subtitle="Eligible papers · filtered by category">{visiblePages.length ? <div className="dashboard-chart"><ResponsiveContainer width="100%" height={220}><BarChart data={visiblePages} margin={{ top: 12, right: 15, left: 0, bottom: 4 }}><CartesianGrid stroke="#24314a" strokeDasharray="3 5" vertical={false}/><XAxis dataKey="label" tick={{ fill: '#91a0b7', fontSize: 10 }}/><YAxis allowDecimals={false} tick={{ fill: '#91a0b7', fontSize: 10 }}/><Tooltip content={<ChartTooltip/>}/><Bar dataKey="paper_count" name="Research papers" fill="#51c8c1" radius={[4, 4, 0, 0]}/></BarChart></ResponsiveContainer></div> : <EmptyState Icon={FileText} title="No page data for this selection" text="Eligible paper page counts appear here when available."/>}</Panel>
      <Panel title="Semantic chunks by paper" subtitle="Current indexed chunks · filtered and bounded to 12 papers">{visibleChunks.length ? <div className="dashboard-chart dashboard-chart-tall"><ResponsiveContainer width="100%" height={Math.max(220, visibleChunks.length * 28)}><BarChart data={visibleChunks} layout="vertical" margin={{ top: 4, right: 18, left: 8, bottom: 4 }}><CartesianGrid stroke="#24314a" strokeDasharray="3 5" horizontal={false}/><XAxis type="number" allowDecimals={false} tick={{ fill: '#91a0b7', fontSize: 9 }}/><YAxis type="category" dataKey="title" width={145} tick={{ fill: '#91a0b7', fontSize: 9 }} tickFormatter={value => value.length > 24 ? `${value.slice(0, 22)}…` : value}/><Tooltip content={<ChartTooltip/>}/><Bar dataKey="chunk_count" name="Indexed chunks" fill="#bd84eb" radius={[0, 4, 4, 0]} onClick={item => item?.payload && navigate(paperLink(item.payload.title))}/></BarChart></ResponsiveContainer></div> : <EmptyState Icon={Layers3} title="No indexed chunks for this selection" text="Current semantic chunks appear after a paper is indexed."/>}</Panel>
    </div>

    <Panel title="Paper semantic similarity" subtitle="Cosine similarity from saved document vectors · computational indicators"><SimilarityHeatmap matrix={analysis?.similarity_matrix} categoryFilter={category} categoryById={categoryById}/></Panel>

    <div className="dashboard-grid dashboard-grid-two">
      <Panel title="Reduced-dimensional paper map" subtitle="Saved corpus-level PCA projection; distances are approximate" action={<PanelLink to="/app/trends">Open trends</PanelLink>}>
        {analysis?.trends?.available && visiblePoints.length ? <><div className="dashboard-chart"><ResponsiveContainer width="100%" height={270}><ScatterChart margin={{ top: 14, right: 18, bottom: 15, left: 8 }}><CartesianGrid stroke="#24314a" strokeDasharray="3 5"/><XAxis type="number" dataKey="x" name="PCA component 1" tick={{ fill: '#91a0b7', fontSize: 9 }} label={{ value: 'PCA component 1', position: 'insideBottom', offset: -6, fill: '#91a0b7', fontSize: 9 }}/><YAxis type="number" dataKey="y" name="PCA component 2" tick={{ fill: '#91a0b7', fontSize: 9 }} label={{ value: 'PCA component 2', angle: -90, position: 'insideLeft', fill: '#91a0b7', fontSize: 9 }}/><Tooltip content={<ChartTooltip/>}/>{[...new Set(visiblePoints.map(item => item.cluster_id || 'unclustered'))].map((group, index) => <Scatter key={group} name={group} data={visiblePoints.filter(item => (item.cluster_id || 'unclustered') === group)} fill={COLORS[index % COLORS.length]} onClick={point => { const item = point?.payload || point; if (item?.title) navigate(paperLink(item.title)) }}/>)}</ScatterChart></ResponsiveContainer></div><p className="dashboard-chart-note">{analysis.trends.cluster_count} clusters · {analysis.trends.run.papers_analyzed} papers in compatible full-corpus run. {projection.description}</p><div className="dashboard-representatives">{analysis.trends.clusters.slice(0, 6).map(cluster => <div key={cluster.cluster_id}><b>{cluster.cluster_id} · {cluster.label}</b><small>{cluster.paper_count} papers · {cluster.representative_papers.map(paper => paper.title).join(' · ')}</small></div>)}</div></> : <RunState section="trend" route="/app/trends"/>}
      </Panel>
      <Panel title="Publication-year coverage" subtitle="Selected-corpus patterns only · never derived from upload time" action={<PanelLink to="/app/trends">View trend analysis</PanelLink>}>
        {analysis?.trends?.available ? <>{yearData.length ? <div className="dashboard-chart"><ResponsiveContainer width="100%" height={220}><BarChart data={yearData} margin={{ top: 12, right: 15, left: 0, bottom: 4 }}><CartesianGrid stroke="#24314a" strokeDasharray="3 5" vertical={false}/><XAxis dataKey="year" tick={{ fill: '#91a0b7', fontSize: 10 }}/><YAxis allowDecimals={false} tick={{ fill: '#91a0b7', fontSize: 10 }}/><Tooltip content={<ChartTooltip/>}/><Bar dataKey="paper_count" name="Papers with source year cue" fill="#e2a362" radius={[4, 4, 0, 0]}/></BarChart></ResponsiveContainer></div> : <EmptyState Icon={Clock3} title="Publication years unavailable" text="No usable publication-year metadata or source cues were found in the compatible run."/>}<div className="dashboard-year-status"><span>Metadata confirmed <b>{analysis.trends.publication_years.confirmed_count}</b></span><span>Source cue, unverified <b>{analysis.trends.publication_years.source_cue_count}</b></span><span>Unknown <b>{analysis.trends.publication_years.unknown_count}</b></span></div><p className="dashboard-chart-note">Publication year evidence is weak when inferred from a document text cue. {analysis.trends.publication_years.scope_note}</p></> : <RunState section="trend" route="/app/trends"/>}
      </Panel>
    </div>

    <div className="dashboard-grid dashboard-grid-two">
      <Panel title="NLP keywords and entity labels" subtitle="Latest saved NLP results for eligible papers">{analysis?.nlp?.top_keywords?.length ? <><div className="dashboard-chart dashboard-chart-tall"><ResponsiveContainer width="100%" height={300}><BarChart data={analysis.nlp.top_keywords} layout="vertical" margin={{ top: 4, right: 15, left: 12, bottom: 0 }}><CartesianGrid stroke="#24314a" strokeDasharray="3 5" horizontal={false}/><XAxis type="number" tick={{ fill: '#91a0b7', fontSize: 9 }}/><YAxis type="category" dataKey="term" width={145} tick={{ fill: '#91a0b7', fontSize: 9 }} tickFormatter={value => value.length > 24 ? `${value.slice(0, 22)}…` : value}/><Tooltip content={<ChartTooltip/>}/><Bar dataKey="document_frequency" name="Distinct papers" fill="#748aff" radius={[0, 4, 4, 0]}/></BarChart></ResponsiveContainer></div><p className="dashboard-chart-note">Keyword frequency is aggregated from per-paper saved NLP outputs. Entity records: {fmt(analysis?.nlp?.analysis_record_entity_count)} across eligible papers.</p><div className="dashboard-mini-bars">{(analysis?.nlp?.entity_categories_from_latest_saved_analyses || []).slice(0, 7).map((item, index) => <span key={item.category}><i style={{ background: COLORS[index % COLORS.length] }}/>{item.category}<b>{fmt(item.count)}</b></span>)}</div></> : <EmptyState Icon={BrainCircuit} title="No saved NLP analyses" text="Complete NLP processing for an eligible paper to see keywords and entities."/>}</Panel>
      <Panel title="Cross-paper concepts" subtitle="Saved knowledge extraction across the indexed corpus" action={<PanelLink to="/app/knowledge">Open knowledge discovery</PanelLink>}>
        {analysis?.knowledge?.available ? <><p className="dashboard-run-note">Run {analysis.knowledge.run.run_id} · {dateTime(analysis.knowledge.run.completed_at)} · {analysis.knowledge.run.papers_analyzed} papers · showing top 12 concepts.</p><div className="dashboard-knowledge-stats"><span>Concepts <b>{fmt(analysis.knowledge.concept_count)}</b></span><span>Shared <b>{fmt(analysis.knowledge.shared_concept_count)}</b></span><span>Corpus-specific <b>{fmt(analysis.knowledge.unique_concept_count)}</b></span></div><div className="dashboard-concept-list">{analysis.knowledge.top_concepts.slice(0, 8).map(concept => <details key={concept.name}><summary><span><b>{concept.name}</b><small>{concept.document_frequency}/{analysis.knowledge.run.papers_analyzed} papers · {concept.scope === 'shared' ? 'shared' : 'one selected paper'}</small></span><i>{concept.total_occurrences} mentions</i></summary><div className="dashboard-concept-detail"><p>{concept.papers.map(paper => <Link to={paperLink(paper.title)} key={paper.document_id}>{paper.title}</Link>)}</p>{concept.evidence.map(item => <blockquote key={item.evidence_id}><b>{item.document_title} · p. {item.page_start ?? '—'}</b><span>{item.excerpt}</span></blockquote>)}</div></details>)}</div><p className="dashboard-chart-note">Detected entities: {fmt(analysis.knowledge.entity_count_detected)} · returned: {fmt(analysis.knowledge.entity_count_returned)}{analysis.knowledge.entities_truncated ? ' (display cap applied)' : ''}. Entity label categories below reflect returned saved entities only.</p><div className="dashboard-mini-bars">{analysis.knowledge.entity_categories_returned.slice(0, 6).map((item, index) => <span key={item.category}><i style={{ background: COLORS[index % COLORS.length] }}/>{item.category}<b>{fmt(item.entity_count)}</b></span>)}</div><div className="dashboard-network-preview"><h4>Knowledge graph preview</h4><p>{analysis.knowledge.graph.node_count} nodes · {analysis.knowledge.graph.edge_count} edges{analysis.knowledge.graph.nodes_truncated || analysis.knowledge.graph.edges_truncated ? ' · saved graph was truncated' : ''}. Co-occurrence does not indicate causation.</p><div className="dashboard-connected">{analysis.knowledge.graph.top_connected_concepts.slice(0, 6).map(item => <span key={item.id} title={`${item.degree} saved graph links`}>{item.label}<i>{item.degree}</i></span>)}</div>{analysis.knowledge.graph.preview_edges.slice(0, 5).map((edge, index) => <small className="dashboard-edge" key={`${edge.source}-${edge.target}-${index}`}>{edge.source} ↔ {edge.target} · {edge.relationship_type || 'co-occurrence'}</small>)}</div></> : <RunState section="knowledge" route="/app/knowledge"/>}
      </Panel>
    </div>

    <div className="dashboard-grid dashboard-grid-two">
      <Panel title="Discovered topics" subtitle="Statistical associations from compatible saved trend run" action={<PanelLink to="/app/trends">Explore trends</PanelLink>}>
        {analysis?.trends?.available ? <><p className="dashboard-run-note">Run {analysis.trends.run.run_id} · {dateTime(analysis.trends.run.completed_at)} · {analysis.trends.run.papers_analyzed} papers · showing at most 12 saved topics.</p><div className="dashboard-chart"><ResponsiveContainer width="100%" height={230}><BarChart data={topicData} margin={{ top: 12, right: 15, left: 0, bottom: 4 }}><CartesianGrid stroke="#24314a" strokeDasharray="3 5" vertical={false}/><XAxis dataKey="topic_id" tick={{ fill: '#91a0b7', fontSize: 9 }}/><YAxis allowDecimals={false} tick={{ fill: '#91a0b7', fontSize: 9 }}/><Tooltip content={<ChartTooltip/>}/><Bar dataKey="paper_count" name="Associated papers" fill="#51c8c1" radius={[4, 4, 0, 0]}/></BarChart></ResponsiveContainer></div><div className="dashboard-topic-list">{topicData.slice(0, 6).map((topic, index) => <div key={topic.topic_id}><i style={{ background: COLORS[index % COLORS.length] }}/><span><b>{topic.label}</b><small>{topic.top_terms.join(' · ')}</small></span><strong>{topic.paper_count}/{analysis.trends.run.papers_analyzed}</strong></div>)}</div><p className="dashboard-chart-note">Prevalence is the number of associated papers in this saved run. Topic weights are not probabilities; topics are selected-corpus patterns, not global trends.</p></> : <RunState section="trend" route="/app/trends"/>}
      </Panel>
      <Panel title="Research-gap candidates" subtitle="Highest-ranked candidates from a compatible full-corpus run" action={<PanelLink to="/app/research-gaps">Review candidates</PanelLink>}>
        {gapData?.available ? <><div className="dashboard-gap-summary"><b>{fmt(gapData.candidate_count)}</b><span>candidates · {gapData.run.papers_analyzed} papers · {Number(gapData.run.duration_ms || 0).toFixed(0)} ms deterministic analysis</span></div><p className="dashboard-run-note">Run {gapData.run.run_id} · completed {dateTime(gapData.run.completed_at)} · top 5 candidate previews.</p>{gapData.candidate_count ? <><div className="dashboard-mini-bars">{Object.entries(gapData.category_distribution).map(([label, value], index) => <span key={label}><i style={{ background: COLORS[index % COLORS.length] }}/>{label.replaceAll('_', ' ')}<b>{value}</b></span>)}</div><div className="dashboard-gap-list">{gapData.candidates.slice(0, 4).map(candidate => <article key={candidate.candidate_id}><header><b>{candidate.title}</b><span>Heuristic score {Number(candidate.priority_score || 0).toFixed(1)}</span></header><small>{candidate.category.replaceAll('_', ' ')} · {candidate.evidence_count} evidence refs · {candidate.papers.map(paper => paper.title).join(' · ')}</small>{candidate.evidence.map(item => <details key={item.evidence_id}><summary>{item.document_title} · p. {item.page_start ?? '—'} · source evidence</summary><blockquote>{item.excerpt}</blockquote></details>)}</article>)}</div></> : <EmptyState Icon={Microscope} title="No candidates met the configured evidence threshold" text="This is not evidence that research gaps do not exist. Review the full workspace or select another corpus scope." action={<Link className="ws-button ws-button-ghost" to="/app/research-gaps">Open research gaps</Link>}/>}<p className="dashboard-integrity"><ShieldIcon/> {gapData.integrity_note}</p></> : <RunState section="research-gap" route="/app/research-gaps"/>}
      </Panel>
    </div>

    <div className="dashboard-grid dashboard-grid-two">
      <Panel title="Comparison activity" subtitle="Real saved document comparisons · sample comparisons excluded" action={<PanelLink to="/app/compare">Open compare</PanelLink>}>
        <div className="dashboard-run-counts"><span>Completed <b>{fmt(analysis?.comparisons?.status_counts?.completed)}</b></span><span>Failed <b>{fmt(analysis?.comparisons?.status_counts?.failed)}</b></span><span>Processing <b>{fmt((analysis?.comparisons?.status_counts?.processing || 0) + (analysis?.comparisons?.status_counts?.queued || 0))}</b></span></div>
        {analysis?.comparisons?.recent?.length ? <div className="dashboard-comparison-list">{analysis.comparisons.recent.map(run => <article key={run.run_id}><div><StatusBadge status={run.status}/><b>{run.papers.join(' · ') || `${run.paper_count} selected papers`}</b></div><small>{dateTime(run.completed_at || run.created_at)} · {run.is_stale ? 'source changed since this comparison' : run.generation_time_ms == null ? 'inference duration unavailable' : `${(run.generation_time_ms / 1000).toFixed(1)} s local inference`}</small>{!run.is_stale && run.similarities.map((pair, index) => <span className="dashboard-similarity-line" key={`${pair.document_a_id}-${pair.document_b_id}-${index}`}>{pair.document_a_title} ↔ {pair.document_b_title}: {pair.cosine_similarity == null ? 'unavailable' : Number(pair.cosine_similarity).toFixed(3)} cosine similarity</span>)}</article>)}</div> : <EmptyState Icon={GitCompareArrows} title="No saved comparison runs" text="Run a real-paper comparison to see it here."/>}
      </Panel>
      <Panel title="Recent research activity" subtitle="Actual stored timestamps · latest bounded events"><div className="dashboard-activity-list">{(data?.activity || []).map((event, index) => <button type="button" key={`${event.type}-${event.occurred_at}-${index}`} onClick={() => navigate(event.route)}><i className={`activity-dot status-${event.status}`}/><span><b>{event.title}</b><small><StatusBadge status={event.status}/>{event.duration_ms == null ? '' : ` · ${(Number(event.duration_ms) / 1000).toFixed(2)} s`} · {dateTime(event.occurred_at)}</small></span><ArrowRight size={13}/></button>)}{!data?.activity?.length && <EmptyState Icon={Clock3} title="No activity records" text="Uploads and analysis runs will appear here when saved."/>}</div></Panel>
    </div>

    <Panel title="Quick actions" subtitle="Open an existing workspace capability"><QuickActions/></Panel>
    <footer className="dashboard-integrity dashboard-integrity-footer"><Sparkles size={14}/><span>All analytics describe the selected stored corpus. Similarities, clusters, topics, extracted entities, and research-gap scores are computational indicators for human review. No corpus statistic implies global scientific coverage or novelty.</span></footer>
  </div>
}

function ShieldIcon() { return <Lightbulb size={14}/> }
