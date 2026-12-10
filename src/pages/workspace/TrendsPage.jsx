import { useEffect, useMemo, useRef, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, Legend, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import { Activity, AlertTriangle, BookOpenText, CalendarDays, CircleHelp, LoaderCircle, Play, RefreshCw, Search, Sparkles } from 'lucide-react'
import { EmptyState, PageIntro, Panel } from '../../components/workspace/WorkspaceUI.jsx'
import { apiErrorMessage, trendsApi } from '../../services/documentsApi.js'
import { requireItems, retryAfterMs } from '../../services/apiErrors.js'
import { clampTrendCount, trendControlLimits } from '../../services/trendConstraints.js'
import { hasWorkspacePreference, readWorkspacePreference, useWorkspacePreference } from '../../services/workspacePreferences.js'
import '../../styles/trends.css'
import '../../styles/trendDetails.css'

const COLORS = ['#8da3ff', '#55c6c0', '#c58bf5', '#e7a86f', '#e47f9b', '#7bc28e', '#d8d56b', '#72a7df', '#dc82d1', '#8cae9c']
const short = (value, max = 25) => value?.length > max ? `${value.slice(0, max - 2)}...` : value
const pageText = evidence => evidence?.page_start == null ? 'page unavailable' : evidence.page_end && evidence.page_end !== evidence.page_start ? `pp. ${evidence.page_start}-${evidence.page_end}` : `p. ${evidence.page_start}`

function EvidenceCard({ id, evidence }) {
  const item = evidence.get(id)
  if (!item) return <p className="trend-muted">No source passage was available for this result.</p>
  return <article className="trend-evidence"><div><b>{item.document_title}</b><span>{pageText(item)}</span></div><small>Document {item.document_id} | chunk {item.chunk_id}</small><p>{item.excerpt}</p></article>
}

function ChartTip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  return <div className="trend-tooltip"><b>{label || payload[0]?.payload?.title || payload[0]?.payload?.label}</b>{payload.map((entry, index) => <span key={index}>{entry.name || entry.dataKey}: {typeof entry.value === 'number' ? Number.isInteger(entry.value) ? entry.value : entry.value.toFixed(3) : entry.value}</span>)}</div>
}

function Projection({ result, clusterFilter, setClusterFilter, selectedDocument, setSelectedDocument }) {
  const rows = (result?.documents || []).filter(item => item.x != null && item.y != null && (clusterFilter === 'all' || (clusterFilter === 'unclustered' ? !item.cluster_id : item.cluster_id === clusterFilter)))
  const groups = [...new Set(rows.map(item => item.cluster_id || 'unclustered'))]
  const selected = result?.documents?.find(item => item.document_id === selectedDocument)
  const clusterById = new Map((result?.clusters || []).map(item => [item.cluster_id, item]))
  if (!rows.length) return <EmptyState Icon={Activity} title="No 2D projection available" text="A PCA projection requires at least two usable stored document vectors."/>
  return <div className="trend-projection-layout">
    <div className="trend-projection-controls"><label>Cluster filter<select value={clusterFilter} onChange={event => setClusterFilter(event.target.value)}><option value="all">All clusters</option>{(result.clusters || []).map(item => <option value={item.cluster_id} key={item.cluster_id}>{item.cluster_id}: {item.label}</option>)}<option value="unclustered">Unclustered documents</option></select></label><span>{result.projection.total_explained_variance_ratio == null ? 'Variance unavailable' : `${(result.projection.total_explained_variance_ratio * 100).toFixed(1)}% variance shown`}</span></div>
    <div className="trend-scatter-wrap"><ResponsiveContainer width="100%" height={350}><ScatterChart margin={{ top: 14, right: 18, bottom: 24, left: 10 }} onClick={state => { const point = state?.activePayload?.[0]?.payload; if (point?.document_id) setSelectedDocument(point.document_id) }}>
      <CartesianGrid strokeDasharray="3 3" stroke="#27334a"/><XAxis type="number" dataKey="x" name="PCA component 1" tick={{ fill: '#a9b6ca', fontSize: 11 }} label={{ value: 'PCA component 1', position: 'insideBottom', offset: -12, fill: '#a9b6ca', fontSize: 11 }}/><YAxis type="number" dataKey="y" name="PCA component 2" tick={{ fill: '#a9b6ca', fontSize: 11 }} label={{ value: 'PCA component 2', angle: -90, position: 'insideLeft', fill: '#a9b6ca', fontSize: 11 }}/><Tooltip content={<ChartTip/>}/><Legend wrapperStyle={{ fontSize: 11, color: '#bac6d8' }}/>
      {groups.map((group, index) => <Scatter key={group || 'unclustered'} name={group === 'unclustered' ? 'Unclustered' : `${group}: ${clusterById.get(group)?.label || ''}`} data={rows.filter(item => (item.cluster_id || 'unclustered') === group)} fill={COLORS[index % COLORS.length]} onClick={point => { const doc = point?.payload || point; if (doc?.document_id) setSelectedDocument(doc.document_id) }}>{rows.filter(item => (item.cluster_id || 'unclustered') === group).map(item => <Cell key={item.document_id} fill={item.document_id === selectedDocument ? '#ffe18a' : COLORS[index % COLORS.length]}/>)}</Scatter>)}
    </ScatterChart></ResponsiveContainer></div>
    <p className="trend-chart-note">{result.projection.description} Click a point to inspect its paper.</p>
    {selected && <aside className="trend-selected-paper"><b>{selected.title}</b><small>{selected.cluster_id || 'No cluster'} | {selected.dominant_topic_id || 'No topic'} | {selected.publication_year.year ?? 'Publication year unknown'}</small><p>{selected.category || 'Category unavailable'} | {selected.page_count} pages</p><span>Document ID: {selected.document_id}</span></aside>}
  </div>
}

function TopicCard({ topic, evidence }) {
  return <article className="trend-topic-card">
    <header><span className="trend-topic-mark">{topic.topic_id.replace('topic-', 'T')}</span><div><h4>{topic.label}</h4><small>Automatically inferred label · {topic.dominant_document_count ?? topic.associated_papers.filter(item => item.dominant).length} dominant assignments · {topic.document_prevalence} associated papers</small></div></header>
    <div className="trend-term-list">{topic.top_terms.map(term => <span key={term.term} title={`NMF component term weight ${term.weight}`}>{term.term}<i>{term.weight.toFixed(3)}</i></span>)}</div>
    <p className="trend-score-note">Term values are NMF component weights, not document frequency or calibrated probabilities.</p>
      <p className="trend-score-note">Normalized document-topic associations are model-derived scores, not calibrated probabilities. A paper is included at score &gt;= {topic.association_threshold} or when this is its dominant topic.</p>
    <details><summary>Associated papers ({topic.associated_papers.length})</summary><ul className="trend-paper-list">{topic.associated_papers.map(item => <li key={item.document_id}><span>{item.title}{item.dominant ? ' (dominant)' : ''}</span><b>{item.association_score.toFixed(3)}</b></li>)}</ul></details>
    {!!topic.representative_passages.length && <div className="trend-evidence-stack"><b>Representative passages (statistical match, not an explicit paper topic label)</b>{topic.representative_passages.map(item => <div key={item.evidence_id}><small>Term matches: {item.matching_topic_terms.join(', ') || 'weighted vocabulary'} | passage score {item.passage_relevance_score.toFixed(3)}</small><EvidenceCard id={item.evidence_id} evidence={evidence}/></div>)}</div>}
  </article>
}

export default function TrendsPage() {
  const [candidates, setCandidates] = useState([])
  const [selectedIds, setSelectedIds] = useWorkspacePreference('trends.selectedIds', [])
  const hadSavedSelection = useRef(hasWorkspacePreference('trends.selectedIds'))
  const [runs, setRuns] = useState([])
  const [run, setRun] = useState(null)
  const [activeRunId, setActiveRunId] = useWorkspacePreference('trends.activeRunId', '')
  const [manualTopics, setManualTopics] = useWorkspacePreference('trends.manualTopics', false)
  const [topicCount, setTopicCount] = useWorkspacePreference('trends.topicCount', 5)
  const [manualClusters, setManualClusters] = useWorkspacePreference('trends.manualClusters', false)
  const [clusterCount, setClusterCount] = useWorkspacePreference('trends.clusterCount', 3)
  const [topTerms, setTopTerms] = useWorkspacePreference('trends.topTerms', 10)
  const [topicSearch, setTopicSearch] = useWorkspacePreference('trends.topicSearch', '')
  const [clusterFilter, setClusterFilter] = useWorkspacePreference('trends.clusterFilter', 'all')
  const [selectedDocument, setSelectedDocument] = useWorkspacePreference('trends.selectedDocument', null)
  const [loading, setLoading] = useState(true)
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState('')
  const loadController = useRef(null)
  const { selectedPaperCount, maximumTopicCount, maximumClusterCount, canSetTopicsManually, canSetClustersManually } = trendControlLimits(selectedIds.length)

  useEffect(() => {
    if (selectedPaperCount < 2 && manualTopics) setManualTopics(false)
    if (selectedPaperCount >= 2) {
      setTopicCount(previous => clampTrendCount(previous, 2, maximumTopicCount))
    }
    if (selectedPaperCount < 3 && manualClusters) setManualClusters(false)
    if (selectedPaperCount >= 3) {
      setClusterCount(previous => clampTrendCount(previous, 2, maximumClusterCount))
    }
  }, [selectedPaperCount, maximumTopicCount, maximumClusterCount, manualTopics, manualClusters, setManualTopics, setManualClusters, setTopicCount, setClusterCount])

  async function loadWorkspace() {
    loadController.current?.abort()
    const controller = new AbortController()
    loadController.current = controller
    setLoading(true)
    setError('')
    try {
      const [candidateData, runData] = await Promise.all([
        trendsApi.candidates({ signal: controller.signal }),
        trendsApi.runs({ signal: controller.signal }),
      ])
      if (controller.signal.aborted) return
      const rows = requireItems(candidateData, 'paper readiness')
      const history = requireItems(runData, 'saved trend runs')
      setCandidates(rows)
      setSelectedIds(previous => hadSavedSelection.current ? previous.filter(id => rows.some(item => item.document_id === id && item.eligible)) : rows.filter(item => item.eligible).map(item => item.document_id))
      hadSavedSelection.current = true
      setRuns(history)
      const active = history.find(item => item.run_id === readWorkspacePreference('trends.activeRunId', '')) || history.find(item => ['queued', 'processing'].includes(item?.status) && item?.run_id)
      if (active) {
        const current = await trendsApi.run(active.run_id, { signal: controller.signal })
        if (!controller.signal.aborted) setRun(current)
      } else setActiveRunId('')
    } catch (err) {
      if (!controller.signal.aborted) setError(apiErrorMessage(err))
    } finally {
      if (!controller.signal.aborted) setLoading(false)
    }
  }

  useEffect(() => {
    loadWorkspace()
    return () => loadController.current?.abort()
  }, [])
  useEffect(() => { if (run?.run_id) setActiveRunId(run.run_id) }, [run?.run_id, setActiveRunId])
  useEffect(() => {
    if (!run?.run_id || !['queued', 'processing'].includes(run.status)) return undefined
    const controller = new AbortController()
    let active = true
    let inFlight = false
    let delay = 2000
    let timer
    const poll = async () => {
      if (document.visibilityState !== 'visible') { timer = window.setTimeout(poll, 5000); return }
      if (!active || inFlight) return
      inFlight = true
      try {
        const next = await trendsApi.run(run.run_id, { signal: controller.signal })
        if (!active) return
        if (!next || next.run_id !== run.run_id || !['queued', 'processing', 'completed', 'completed_with_warnings', 'failed'].includes(next.status)) {
          throw new Error('The trend run response was incomplete. Refresh saved runs and try again.')
        }
        setRun(next)
        if (['completed', 'completed_with_warnings', 'failed'].includes(next.status)) {
          setRuns(previous => [{ ...next, summary: next.result ? { topic_count: next.result.topic_count, cluster_count: next.result.cluster_count } : null }, ...previous.filter(item => item.run_id !== next.run_id)])
        } else {
          delay = 2000
        }
      } catch (err) {
        if (active && !controller.signal.aborted) {
          setError(apiErrorMessage(err))
          delay = Math.max(Math.min(delay * 2, 15000), retryAfterMs(err))
        }
      } finally {
        inFlight = false
        if (active && !controller.signal.aborted && ['queued', 'processing'].includes(run.status)) timer = window.setTimeout(poll, delay)
      }
    }
    timer = window.setTimeout(poll, delay)
    return () => { active = false; window.clearTimeout(timer); controller.abort() }
  }, [run?.run_id, run?.status])

  async function startAnalysis() {
    if (!selectedIds.length) return setError('Select at least one eligible research paper.')
    if (manualTopics && topicCount > selectedIds.length) return setError('Topic count cannot exceed the selected paper count.')
    if (manualClusters && clusterCount >= selectedIds.length) return setError('Cluster count must be less than the number of selected papers.')
    setStarting(true); setError(''); setSelectedDocument(null)
    try {
      const created = await trendsApi.analyze({ document_ids: selectedIds, topic_count: manualTopics ? Number(topicCount) : null, cluster_count: manualClusters ? Number(clusterCount) : null, top_term_count: Number(topTerms) })
      setRun({ ...created, result: null })
      setRuns(previous => [{ ...created, summary: null }, ...previous])
    } catch (err) { setError(apiErrorMessage(err)) }
    finally { setStarting(false) }
  }

  async function openRun(id) {
    try {
      const selected = await trendsApi.run(id)
      setRun(selected); setError(''); setSelectedDocument(null); setClusterFilter('all')
    } catch (err) { setError(apiErrorMessage(err)) }
  }

  const result = run?.result
  const evidence = useMemo(() => new Map((result?.evidence || []).map(item => [item.evidence_id, item])), [result?.evidence])
  const visibleTopics = useMemo(() => {
    const query = topicSearch.trim().toLowerCase()
    return (result?.topics || []).filter(topic => !query || `${topic.label} ${topic.top_terms.map(item => item.term).join(' ')}`.toLowerCase().includes(query))
  }, [result?.topics, topicSearch])
  const visibleCandidates = candidates.filter(item => item.eligible)
  const allSelected = visibleCandidates.length > 0 && visibleCandidates.every(item => selectedIds.includes(item.document_id))
  const knownYears = result?.publication_years?.known_paper_count || 0
  const uncertainYears = result?.publication_years?.uncertain_paper_count || 0
  const topicColors = useMemo(() => new Map((result?.topics || []).map((topic, index) => [topic.topic_id, COLORS[index % COLORS.length]])), [result?.topics])

  return <div className="trends-page">
    <PageIntro eyebrow="CORPUS ANALYSIS" title="Topic and Research Trends" description="Explore themes and patterns computed from your selected papers. Results describe this corpus and are not claims about global research trends." actions={<button className="trends-button" type="button" onClick={loadWorkspace}><RefreshCw size={13}/>Refresh corpus</button>}/>
    {error && <div className="trends-error" role="alert"><AlertTriangle size={15}/>{error}</div>}

    <Panel title="Analysis configuration" subtitle="Uses eligible paper text once for TF-IDF and reuses saved semantic chunk vectors. No Ollama call or new model download is required." action={<span className="trends-selection-count">{loading ? 'Loading paper readiness…' : `${selectedIds.length} selected · ${visibleCandidates.length} eligible`}</span>}>
      {loading ? <div className="trends-loading" role="status"><LoaderCircle size={17}/>Loading document readiness…</div> : error && !candidates.length ? <EmptyState Icon={AlertTriangle} title="Could not load research readiness" text={error} action={<button className="trends-button" type="button" onClick={loadWorkspace}>Retry loading</button>}/> : !visibleCandidates.length ? <EmptyState Icon={BookOpenText} title="No eligible research papers" text="Upload research PDFs, complete NLP analysis, and create current semantic indexes first. The CV and other ineligible documents are excluded."/> : <>
        <div className="trends-picker-tools"><button type="button" onClick={() => setSelectedIds(allSelected ? [] : visibleCandidates.map(item => item.document_id))}>{allSelected ? 'Clear selection' : 'Select all eligible'}</button><span>CPU bounded | maximum {visibleCandidates.length} eligible in this corpus</span></div>
        <div className="trends-paper-picker">{candidates.map(item => <label key={item.document_id} className={`trends-paper-choice ${item.eligible ? '' : 'is-ineligible'}`}><input type="checkbox" disabled={!item.eligible} checked={item.eligible && selectedIds.includes(item.document_id)} onChange={() => setSelectedIds(previous => previous.includes(item.document_id) ? previous.filter(id => id !== item.document_id) : [...previous, item.document_id])}/><span><b>{item.title}</b><small>{item.category || 'Category unavailable'} | {item.page_count} pages{!item.eligible ? ` | Not selectable: ${item.reason}` : ''}</small></span></label>)}</div>
        <div className="trends-config-row">
          <label className="trends-toggle"><input type="checkbox" checked={manualTopics} disabled={!canSetTopicsManually} onChange={event => setManualTopics(event.target.checked)}/>Set topic count manually</label>{manualTopics ? <label>Topics<input type="number" min="2" max={maximumTopicCount} value={topicCount} onChange={event => setTopicCount(event.target.value)}/></label> : <span>{!canSetTopicsManually ? 'Topics: select at least two papers for manual topic settings' : 'Topics: automatic safe count (up to 5)'}</span>}
          <label className="trends-toggle"><input type="checkbox" checked={manualClusters} disabled={!canSetClustersManually} onChange={event => setManualClusters(event.target.checked)}/>Set cluster count manually</label>{manualClusters ? <label>Clusters<input type="number" min="2" max={maximumClusterCount} value={clusterCount} onChange={event => setClusterCount(event.target.value)}/></label> : <span>{!canSetClustersManually ? 'Clusters: select at least three papers for clustering' : 'Clusters: choose from valid k by silhouette where possible'}</span>}
          <label>Top terms<input type="number" min="5" max="20" value={topTerms} onChange={event => setTopTerms(event.target.value)}/></label>
          <button className="trends-button trends-primary" type="button" disabled={!selectedIds.length || starting || ['queued', 'processing'].includes(run?.status)} onClick={startAnalysis}><Play size={13}/>{starting ? 'Starting...' : 'Run analysis'}</button>
        </div>
      </>}
    </Panel>

    {run && <Panel title="Analysis run" subtitle={`${run.papers_analyzed || run.document_ids?.length || 0} selected papers | created ${run.created_at ? new Date(run.created_at).toLocaleString() : 'now'}`}>
      <div className={`trends-run-status status-${run.status}`}><span/><b>{run.status?.replaceAll('_', ' ')}</b>{run.is_stale && <em>Source data changed; this result is stale.</em>}{run.error_message && <p>{run.error_message}</p>}</div>
      {['queued', 'processing'].includes(run.status) && <div className="trends-working"><LoaderCircle size={16}/>Running CPU topic and clustering analysis. This may take a short while.</div>}
    </Panel>}

    {result && <>
      <div className="trends-stats">
        <article><span>Papers analyzed</span><b>{result.papers_analyzed}</b><small>actual eligible selection</small></article>
        <article><span>Topics discovered</span><b>{result.topic_count}</b><small>TF-IDF + NMF</small></article>
        <article><span>Semantic clusters</span><b>{result.cluster_count || 'Not computed'}</b><small>{result.clustering.silhouette_score == null ? 'silhouette unavailable' : `silhouette ${result.clustering.silhouette_score.toFixed(3)}`}</small></article>
        <article><span>Publication years</span><b>{knownYears}/{result.papers_analyzed}</b><small>{result.publication_years.unknown_paper_count} unknown · {uncertainYears} uncertain; no file dates substituted</small></article>
        <article><span>Topic diversity</span><b>{result.topic_diversity == null ? 'n/a' : result.topic_diversity.toFixed(3)}</b><small>unique top terms / all top-term slots</small></article>
        <article><span>Analysis time</span><b>{(result.duration_ms / 1000).toFixed(1)}s</b><small>text + saved embeddings</small></article>
      </div>
      {run.is_stale && <div className="trends-warning"><AlertTriangle size={14}/>Input data has changed since this run. Generate a new result to analyze current sources.</div>}
      {result.input_warnings?.map((item, index) => <div className="trends-warning" key={index}><CircleHelp size={14}/>{item}</div>)}

      <div className="trends-grid">
        <Panel title="Topic prevalence" subtitle="Associated-paper counts per inferred topic, not dominant assignments, term weights, or population estimates.">
          {result.topics.length ? <div className="trends-chart"><ResponsiveContainer width="100%" height={260}><BarChart data={result.topics.map(item => ({ label: short(item.label, 35), count: item.document_prevalence, fullLabel: item.label }))} margin={{ top: 10, right: 12, left: 0, bottom: 62 }}><CartesianGrid strokeDasharray="3 3" stroke="#27334a"/><XAxis dataKey="label" angle={-30} textAnchor="end" interval={0} height={70} tick={{ fill: '#a9b6ca', fontSize: 10 }}/><YAxis allowDecimals={false} tick={{ fill: '#a9b6ca', fontSize: 10 }}/><Tooltip content={<ChartTip/>}/><Bar dataKey="count" name="Associated papers" radius={[4, 4, 0, 0]}>{result.topics.map((topic, index) => <Cell key={topic.topic_id} fill={topicColors.get(topic.topic_id) || COLORS[index % COLORS.length]}/>)}</Bar></BarChart></ResponsiveContainer></div> : <p className="trends-empty-note">Topic modelling is unavailable for this text.</p>}
        </Panel>
        <Panel title="Publication-year distribution" subtitle="Only explicit first-page publication statements or structured publication-year metadata are counted. Copyright and citation-metadata years remain uncertain.">
          {result.publication_years.distribution.length ? <div className="trends-chart"><ResponsiveContainer width="100%" height={260}><BarChart data={result.publication_years.distribution} margin={{ top: 10, right: 12, left: 0, bottom: 20 }}><CartesianGrid strokeDasharray="3 3" stroke="#27334a"/><XAxis dataKey="year" tick={{ fill: '#98a6bd', fontSize: 9 }}/><YAxis allowDecimals={false} tick={{ fill: '#98a6bd', fontSize: 8 }}/><Tooltip content={<ChartTip/>}/><Bar dataKey="paper_count" name="Papers" fill="#68bfc3" radius={[4, 4, 0, 0]}/></BarChart></ResponsiveContainer></div> : <div className="trends-empty-note">Publication years are unavailable from the selected papers' metadata and first-page evidence.</div>}
          <div className="trends-year-evidence">{result.documents.filter(item => item.publication_year.year != null).map(item => <span key={item.document_id}>{item.publication_year.year}: {item.title} <i>{item.publication_year.source_type.replaceAll('_', ' ')}</i>{item.publication_year.evidence_id && <details><summary>View source evidence</summary><EvidenceCard id={item.publication_year.evidence_id} evidence={evidence}/></details>}</span>)}</div>
          {!!result.publication_years.uncertain_years?.length && <div className="trends-year-evidence"><b>Uncertain year cues (excluded from temporal counts)</b>{result.publication_years.uncertain_years.map(item => <span key={item.document_id}>{item.candidate_year ?? 'Year unavailable'}: {item.title} <i>{item.source_type.replaceAll('_', ' ')}</i></span>)}</div>}
        </Panel>
      </div>

      <Panel title="Discovered topic explorer" subtitle="Labels are generated from each topic's top weighted TF-IDF terms. Search terms, papers, or topic labels." action={<label className="trends-search"><Search size={13}/><input value={topicSearch} onChange={event => setTopicSearch(event.target.value)} placeholder="Search topics and terms"/></label>}>
        {visibleTopics.length ? <div className="trends-topic-grid">{visibleTopics.map(topic => <TopicCard key={topic.topic_id} topic={topic} evidence={evidence}/>)}</div> : <EmptyState Icon={Sparkles} title="No discovered topics" text={result.topic_model_status === 'insufficient_data' ? 'No usable text vocabulary remained after preprocessing.' : 'No topics match this search.'}/>}
      </Panel>

      <div className="trends-grid">
        <Panel title="Semantic document clusters" subtitle="K-means groups normalized means of saved chunk embeddings. Cluster keywords are TF-IDF terms; clusters are geometric groupings, not claims of research agreement.">
          {result.clusters.length ? <div className="trend-cluster-grid">{result.clusters.map((cluster, index) => <article key={cluster.cluster_id}><header><i style={{ background: COLORS[index % COLORS.length] }}/><b>{cluster.cluster_id}: {cluster.label}</b><span>{cluster.size} papers</span></header><div className="trends-term-list">{cluster.keywords.slice(0, 8).map(term => <span key={term.term}>{term.term}</span>)}</div><ul>{cluster.document_ids.map(id => <li key={id}>{result.documents.find(item => item.document_id === id)?.title}</li>)}</ul><small>Representatives: {cluster.representative_document_ids.map(id => result.documents.find(item => item.document_id === id)?.title).join(' | ')}</small></article>)}</div> : <EmptyState Icon={Activity} title="Clustering not performed" text={result.clustering.selection_method}/>}
          {!!result.similarity_pairs?.length && <div className="trends-similar-pairs"><b>Closest document pairs by stored-vector cosine</b>{result.similarity_pairs.slice(0, 6).map(pair => <p key={`${pair.document_a_id}:${pair.document_b_id}`}><span>{result.documents.find(item => item.document_id === pair.document_a_id)?.title} / {result.documents.find(item => item.document_id === pair.document_b_id)?.title}</span><strong>{pair.cosine_similarity.toFixed(3)}</strong></p>)}</div>}
          <p className="trends-chart-note">{result.clustering.selection_method}{result.clustering.candidate_scores?.length ? ` Candidate silhouette scores: ${result.clustering.candidate_scores.map(item => `${item.cluster_count}=${item.silhouette_score == null ? 'n/a' : item.silhouette_score.toFixed(3)}`).join(', ')}.` : ''} Silhouette describes geometric separation only, not scientific validity or research agreement.</p>
        </Panel>
        <Panel title="2D semantic projection" subtitle="PCA over existing document embeddings; projection distances are approximate and may distort the original space.">
          <Projection result={result} clusterFilter={clusterFilter} setClusterFilter={setClusterFilter} selectedDocument={selectedDocument} setSelectedDocument={setSelectedDocument}/>
        </Panel>
      </div>

      <div className="trends-grid">
        <Panel title="Topic prevalence by publication year" subtitle="Association counts for known years only. No trend direction is inferred from this small corpus.">
          {knownYears ? <div className="trends-heatmap"><div className="trends-heatmap-row header"><span>Topic</span>{result.publication_years.distribution.map(item => <b key={item.year}>{item.year}</b>)}</div>{result.publication_years.topic_prevalence_by_year?.map(row => <div className="trends-heatmap-row" key={row.topic_id}><span>{row.label}</span>{result.publication_years.distribution.map(year => { const count = row.year_counts.find(item => item.year === year.year)?.paper_count || 0; return <b key={year.year} style={{ opacity: count ? Math.min(1, 0.3 + count * 0.22) : 0.12 }}>{count || '-'}</b> })}</div>)}</div> : <div className="trends-empty-note">Insufficient publication-year metadata for a year-by-topic view. {result.publication_years.unknown_paper_count} selected papers have unknown years.</div>}
        </Panel>
        <Panel title="Topic-document association matrix" subtitle="Normalized within-paper NMF weights. Dominant topic is shown for every paper with usable text.">
          {result.topic_association_matrix?.length && result.topics.length ? <div className="trends-matrix-wrap"><table className="trends-matrix"><thead><tr><th>Research paper</th>{result.topics.map((topic, index) => <th key={topic.topic_id} title={topic.label}><i style={{ background: topicColors.get(topic.topic_id) || COLORS[index % COLORS.length] }}/>{topic.topic_id.replace('topic-', 'T')}</th>)}</tr></thead><tbody>{result.topic_association_matrix.map(row => <tr key={row.document_id}><th title={row.title}>{short(row.title, 34)}</th>{result.topics.map(topic => { const score = row.topic_weights[topic.topic_id] || 0; return <td key={topic.topic_id} title={`${topic.label}: ${score.toFixed(3)}`} style={{ background: `${topicColors.get(topic.topic_id)}${Math.round(score * 95 + 12).toString(16).padStart(2, '0')}` }}>{score.toFixed(2)}</td> })}</tr>)}</tbody></table></div> : <div className="trends-empty-note">No topic associations are available for this corpus.</div>}
        </Panel>
      </div>

      <div className="trends-grid">
        <Panel title="Topic overlap and cross-topic relationships" subtitle="Shared terms and paper overlap indicate co-occurrence only, not causation.">
          {result.topic_relationships.length ? <div className="trends-relationship-list">{result.topic_relationships.slice(0, 30).map(item => <article key={`${item.topic_a_id}:${item.topic_b_id}`}><b>{item.topic_a_id} <span>↔</span> {item.topic_b_id}</b><small>{item.shared_paper_count} papers in both topics | top-term Jaccard {item.top_term_jaccard.toFixed(3)}</small><p>{item.shared_top_terms.length ? `Shared top terms: ${item.shared_top_terms.join(', ')}` : 'No shared top terms in the returned term lists.'}</p></article>)}</div> : <p className="trends-empty-note">No topic overlap was detected.</p>}
          {!!result.topic_category_overlap?.length && <div className="trends-category-overlap"><b>Topic coverage across stored document categories</b>{result.topic_category_overlap.map(item => <p key={item.topic_id}><span>{item.topic_id}: {item.label}</span><small>{item.categories.map(row => `${row.category} (${row.paper_count})`).join(' | ')}</small></p>)}<small>Categories come from document records and are not independently verified domains.</small></div>}
          {!!result.topic_cluster_associations?.length && <div className="trends-topic-cluster"><b>Topic association across semantic clusters</b>{result.topic_cluster_associations.map(row => <p key={row.topic_id}><span>{row.topic_id}: {row.label}</span><small>{row.clusters.map(cell => `${cell.cluster_id} ${cell.paper_count}`).join(' | ')}</small></p>)}</div>}
        </Panel>
        <Panel title="Analysis diagnostics" subtitle="Computed from actual matrices and source records for this run.">
          <dl className="trends-diagnostics"><div><dt>Topic diversity</dt><dd>{result.topic_diversity ?? 'n/a'} <small>{result.topic_diversity_method}</small></dd></div><div><dt>Mean top-term Jaccard overlap</dt><dd>{result.mean_top_term_jaccard_overlap ?? 'n/a'} <small>Mean pairwise overlap of the returned top ten terms.</small></dd></div><div><dt>Topic coverage</dt><dd>{result.topic_coverage.percent}% <small>{result.topic_coverage.papers_with_dominant_topic} of {result.topic_coverage.selected_paper_count} selected papers have a dominant topic.</small></dd></div><div><dt>PCA explained variance</dt><dd>{result.projection.total_explained_variance_ratio == null ? 'unavailable' : `${(result.projection.total_explained_variance_ratio * 100).toFixed(1)}%`} <small>{result.projection.description}</small></dd></div><div><dt>Publication metadata</dt><dd>{knownYears} known / {uncertainYears} uncertain / {result.publication_years.unknown_paper_count} unknown <small>Only first-page publication statements or structured publication-year values count as known; copyright and PDF citation years remain uncertain.</small></dd></div></dl>
        </Panel>
      </div>

      <p className="trends-method-note"><CalendarDays size={14}/>Observed topic and year patterns describe only the selected papers. No global, emerging, declining, causal, or novelty claim is generated. Existing NLP, PDF text, chunk embeddings, and source records remain unchanged.</p>
    </>}

    <Panel title="Saved trend runs" subtitle="Open any stored analysis. Runs are marked stale if text, NLP outputs, or semantic index source data change.">
      {loading ? <p className="trends-muted" role="status">Loading saved trend runs…</p> : error ? <p className="trends-muted" role="alert">Saved trend runs could not be loaded. Retry loading to check again.</p> : runs.length ? <div className="trends-run-history">{runs.map(item => <button type="button" key={item.run_id} className={run?.run_id === item.run_id ? 'active' : ''} onClick={() => openRun(item.run_id)}><b>{item.status?.replaceAll('_', ' ') || 'status unavailable'}</b><span>{item.summary?.topic_count ?? 0} topics | {item.summary?.cluster_count ?? 0} clusters | {item.papers_analyzed ?? item.document_ids?.length ?? 0} papers</span>{item.is_stale && <i>stale</i>}</button>)}</div> : <p className="trends-muted">No saved topic runs yet.</p>}
    </Panel>
  </div>
}
