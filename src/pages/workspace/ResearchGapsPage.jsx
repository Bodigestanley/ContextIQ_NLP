import { useEffect, useMemo, useRef, useState } from 'react'
import { AlertTriangle, BookOpenText, CheckCircle2, CircleHelp, LoaderCircle, Play, RefreshCw, Search, ShieldAlert } from 'lucide-react'
import { EmptyState, PageIntro, Panel } from '../../components/workspace/WorkspaceUI.jsx'
import { apiErrorMessage, researchGapsApi } from '../../services/documentsApi.js'
import { requireItems, retryAfterMs } from '../../services/apiErrors.js'
import { hasWorkspacePreference, readWorkspacePreference, useWorkspacePreference } from '../../services/workspacePreferences.js'
import '../../styles/researchGaps.css'

const CATEGORIES = [
  ['methodological_gap', 'Methodological limitation'],
  ['dataset_evaluation_gap', 'Dataset and evaluation'],
  ['technology_integration_opportunity', 'Technology integration'],
  ['corpus_coverage_observation', 'Selected-corpus coverage'],
  ['future_research_opportunity', 'Future research direction'],
  ['unresolved_research_question', 'Unresolved challenge'],
]
const labelFor = value => CATEGORIES.find(([key]) => key === value)?.[1] || value?.replaceAll('_', ' ')
const pageLabel = item => item.page_start == null ? 'Page unavailable' : item.page_end && item.page_end !== item.page_start ? `pp. ${item.page_start}–${item.page_end}` : `p. ${item.page_start}`

function CandidatePaperMap({ candidates }) {
  const rows = candidates.slice(0, 10)
  const papers = [...new Map(rows.flatMap(candidate => candidate.related_papers).map(paper => [paper.document_id, paper])).values()].slice(0, 10)
  if (!rows.length) return <div className="gap-empty-mini">No candidate-to-paper links to display.</div>
  const height = Math.max(190, rows.length * 44 + 30)
  return <div className="gap-paper-map-wrap"><svg className="gap-paper-map" viewBox={`0 0 760 ${height}`} role="img" aria-label="Candidate to supporting paper relationships">
    {rows.map((candidate, index) => {
      const y = 22 + index * 44
      return <g key={candidate.candidate_id}><text x="10" y={y + 4} className="gap-svg-label">{candidate.title.slice(0, 37)}{candidate.title.length > 37 ? '…' : ''}</text>
        {candidate.related_document_ids.map(id => { const paperIndex = papers.findIndex(paper => paper.document_id === id); if (paperIndex < 0) return null; const paperY = 22 + paperIndex * 44; return <line key={id} x1="300" y1={y} x2="460" y2={paperY} className="gap-map-link"/> })}
      </g>
    })}
    {papers.map((paper, index) => <g key={paper.document_id}><circle cx="470" cy={22 + index * 44} r="5" className="gap-map-paper-dot"/><text x="485" y={26 + index * 44} className="gap-svg-label">{paper.title.slice(0, 33)}{paper.title.length > 33 ? '…' : ''}</text></g>)}
  </svg></div>
}

function EvidenceCards({ ids, byId, kind }) {
  const records = (ids || []).map(id => byId.get(id)).filter(Boolean)
  if (!records.length) return <p className="gap-muted">No passage was retrieved for this section.</p>
  return <div className="gap-evidence-list">{records.map(item => <details key={item.evidence_id}>
    <summary><span><b>{item.paper_title}</b><small>{kind || item.evidence_type?.replaceAll('_', ' ')}</small></span><span className="gap-evidence-location">{pageLabel(item)}</span></summary>
    <small className="gap-evidence-meta">{item.section?.replaceAll('_', ' ') || 'Source passage'} · {item.evidence_id}</small>
    <p>{item.excerpt}</p>
  </details>)}</div>
}

function ScoreDetails({ breakdown }) {
  const rows = Object.entries(breakdown?.components_0_to_100 || {})
  return <details className="gap-score-details"><summary>Heuristic score breakdown</summary>
    <p>Weighted mean of available 0–100 components. Missing values stay unavailable and the configured weights are renormalized. This is not a probability.</p>
    {rows.map(([key, value]) => <div key={key}><span>{key.replaceAll('_', ' ')}</span><b>{value == null ? 'Not assessed' : `${value}/100`}</b><i>{breakdown.configured_weights?.[key] ?? 0} configured weight</i></div>)}
    <small>Weights used: {Object.entries(breakdown?.weights_used_renormalized_for_available_components || {}).map(([key, value]) => `${key.replaceAll('_', ' ')} ${value}`).join(' · ') || 'none'}</small>
  </details>
}

export default function ResearchGapsPage() {
  const [papers, setPapers] = useState([])
  const [selectedIds, setSelectedIds] = useWorkspacePreference('gaps.selectedIds', [])
  const hadSavedSelection = useRef(hasWorkspacePreference('gaps.selectedIds'))
  const [history, setHistory] = useState([])
  const [run, setRun] = useState(null)
  const [selectedCandidateId, setSelectedCandidateId] = useWorkspacePreference('gaps.selectedCandidateId', '')
  const [activeRunId, setActiveRunId] = useWorkspacePreference('gaps.activeRunId', '')
  const [categories, setCategories] = useWorkspacePreference('gaps.categories', CATEGORIES.map(([key]) => key))
  const [maximum, setMaximum] = useWorkspacePreference('gaps.maximum', 12)
  const [minimumEvidence, setMinimumEvidence] = useWorkspacePreference('gaps.minimumEvidence', 1)
  const [filterCategory, setFilterCategory] = useWorkspacePreference('gaps.filterCategory', 'all')
  const [sort, setSort] = useWorkspacePreference('gaps.sort', 'priority')
  const [search, setSearch] = useWorkspacePreference('gaps.search', '')
  const [loading, setLoading] = useState(true)
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState('')
  const loadController = useRef(null)

  async function loadWorkspace() {
    loadController.current?.abort()
    const controller = new AbortController()
    loadController.current = controller
    setLoading(true)
    setError('')
    try {
      const [candidateData, historyData] = await Promise.all([
        researchGapsApi.candidates({ signal: controller.signal }),
        researchGapsApi.runs({ signal: controller.signal }),
      ])
      if (controller.signal.aborted) return
      const rows = requireItems(candidateData, 'paper readiness')
      const history = requireItems(historyData, 'saved research-gap runs')
      setPapers(rows)
      setSelectedIds(previous => hadSavedSelection.current ? previous.filter(id => rows.some(row => row.document_id === id && row.eligible)) : rows.filter(row => row.eligible).map(row => row.document_id))
      hadSavedSelection.current = true
      setHistory(history)
      const active = history.find(item => item.run_id === readWorkspacePreference('gaps.activeRunId', '')) || history.find(item => ['queued', 'processing'].includes(item?.status) && item?.run_id)
      if (active) {
        const current = await researchGapsApi.run(active.run_id, { signal: controller.signal })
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
    let delay = 1800
    let timer
    const poll = async () => {
      if (document.visibilityState !== 'visible') { timer = window.setTimeout(poll, 5000); return }
      if (!active || inFlight) return
      inFlight = true
      try {
        const next = await researchGapsApi.run(run.run_id, { signal: controller.signal })
        if (!active) return
        if (!next || next.run_id !== run.run_id || !['queued', 'processing', 'completed', 'completed_with_warnings', 'failed'].includes(next.status)) {
          throw new Error('The research-gap run response was incomplete. Refresh saved runs and try again.')
        }
        setRun(next)
        if (['completed', 'completed_with_warnings', 'failed'].includes(next.status)) {
          setHistory(previous => [{ ...next, summary: next.result ? { candidate_count: next.result.candidates?.length || 0 } : null }, ...previous.filter(item => item.run_id !== next.run_id)])
        } else {
          delay = 1800
        }
        setError('')
      } catch (err) {
        if (active && !controller.signal.aborted) { setError(apiErrorMessage(err)); delay = Math.max(Math.min(delay * 2, 15000), retryAfterMs(err)) }
      } finally {
        inFlight = false
        if (active && !controller.signal.aborted && ['queued', 'processing'].includes(run.status)) timer = window.setTimeout(poll, delay)
      }
    }
    timer = window.setTimeout(poll, delay)
    return () => { active = false; window.clearTimeout(timer); controller.abort() }
  }, [run?.run_id, run?.status])

  const result = run?.result
  const evidenceById = useMemo(() => new Map((result?.evidence || []).map(item => [item.evidence_id, item])), [result])
  const candidates = useMemo(() => {
    let rows = result?.candidates || []
    if (filterCategory !== 'all') rows = rows.filter(item => item.category === filterCategory)
    if (search.trim()) { const query = search.toLowerCase(); rows = rows.filter(item => `${item.title} ${item.description} ${item.related_concepts.map(term => term.name).join(' ')}`.toLowerCase().includes(query)) }
    return [...rows].sort((a, b) => sort === 'title' ? a.title.localeCompare(b.title) : sort === 'category' ? a.category.localeCompare(b.category) : b.priority_score - a.priority_score)
  }, [result, filterCategory, search, sort])
  const selectedCandidate = candidates.find(item => item.candidate_id === selectedCandidateId) || candidates[0]
  const categoriesInResult = Object.entries(result?.category_distribution || {})
  const maxCategoryCount = Math.max(1, ...categoriesInResult.map(([, value]) => value))

  async function startDiscovery() {
    setStarting(true); setError('')
    try {
      const created = await researchGapsApi.analyze({ document_ids: selectedIds, categories, maximum_candidates: Number(maximum), minimum_evidence: Number(minimumEvidence), include_llm_refinement: false })
      setRun(created); setSelectedCandidateId('')
    } catch (err) { setError(apiErrorMessage(err)) }
    finally { setStarting(false) }
  }
  async function openSavedRun(id) {
    setError('')
    try { const data = await researchGapsApi.run(id); setRun(data); setSelectedCandidateId('') }
    catch (err) { setError(apiErrorMessage(err)) }
  }
  const allSelected = papers.filter(item => item.eligible).length > 0 && papers.filter(item => item.eligible).every(item => selectedIds.includes(item.document_id))

  return <div className="research-gaps-page">
    <PageIntro eyebrow="EVIDENCE-BASED DISCOVERY" title="Research Gap Candidates" description="Review limitations, author-stated directions, unresolved challenges, and selected-corpus coverage with page-linked source evidence." actions={<button className="gap-button gap-primary" disabled={starting || loading || selectedIds.length === 0} onClick={startDiscovery}>{starting || ['queued', 'processing'].includes(run?.status) ? <LoaderCircle size={14} className="gap-spin"/> : <Play size={14}/>}Discover research gaps</button>}/>
    <div className="gap-integrity-notice"><ShieldAlert size={16}/><span>These research-gap candidates are generated from the selected document corpus. They are suggestions for further investigation and do not establish global research novelty. Additional literature review and expert validation are required.</span></div>
    {error && <div className="gap-error"><AlertTriangle size={15}/>{error}</div>}
    <Panel title="Configure discovery" subtitle="Only eligible research papers with current text, NLP, and semantic indexes can be selected." action={<span className="gap-selected-count">{loading ? 'Loading paper readiness…' : `${selectedIds.length} selected · ${papers.filter(item => item.eligible).length} eligible`}</span>}>
      {loading ? <div className="gap-loading" role="status"><LoaderCircle size={16} className="gap-spin"/>Loading document readiness…</div> : error && !papers.length ? <EmptyState Icon={ShieldAlert} title="Could not load research readiness" text={error} action={<button className="gap-button" type="button" onClick={loadWorkspace}>Retry loading</button>}/> : !papers.some(item => item.eligible) ? <EmptyState Icon={BookOpenText} title="No eligible research papers" text="Upload research PDFs, complete NLP analysis, and build current semantic indexes. CV documents are excluded."/> : <>
        <div className="gap-config-tools"><button type="button" onClick={() => setSelectedIds(allSelected ? [] : papers.filter(item => item.eligible).map(item => item.document_id))}>{allSelected ? 'Clear selection' : 'Select all eligible'}</button><span>CPU-bounded · maximum 20 papers</span></div>
        <div className="gap-paper-picker">{papers.map(item => <label key={item.document_id} className={`gap-paper-choice ${item.eligible ? '' : 'ineligible'}`}><input type="checkbox" disabled={!item.eligible} checked={item.eligible && selectedIds.includes(item.document_id)} onChange={() => setSelectedIds(previous => previous.includes(item.document_id) ? previous.filter(id => id !== item.document_id) : [...previous, item.document_id])}/><span><b>{item.title}</b><small>{item.page_count} pages{!item.eligible ? ` · Not selectable: ${item.reason}` : ''}</small></span></label>)}</div>
        <div className="gap-options"><fieldset><legend>Candidate categories</legend>{CATEGORIES.map(([key, label]) => <label key={key}><input type="checkbox" checked={categories.includes(key)} onChange={() => setCategories(previous => previous.includes(key) ? previous.filter(item => item !== key) : [...previous, key])}/>{label}</label>)}</fieldset><label>Maximum candidates<select value={maximum} onChange={event => setMaximum(event.target.value)}>{[6, 8, 12, 16, 20].map(value => <option key={value}>{value}</option>)}</select></label><label>Minimum evidence passages<select value={minimumEvidence} onChange={event => setMinimumEvidence(event.target.value)}>{[1, 2, 3, 4, 5].map(value => <option key={value}>{value}</option>)}</select></label><span className="gap-local-note">Deterministic extraction · no Ollama call · stored embeddings reused</span></div>
      </>}
    </Panel>
    {run && <>
      <div className={`gap-run-status status-${run.status}`}><span>{['queued', 'processing'].includes(run.status) ? <LoaderCircle size={15} className="gap-spin"/> : run.status === 'failed' ? <AlertTriangle size={15}/> : <CheckCircle2 size={15}/>}</span><b>{run.status.replaceAll('_', ' ')}</b><small>{run.is_stale ? 'Source data changed since this run; results are stale.' : `${run.papers_analyzed} selected papers`}</small>{run.error_message && <p>{run.error_message}</p>}</div>
      {result && <>
        <div className="gap-stats"><article><small>Papers analyzed</small><b>{result.papers_analyzed}</b><span>selected research papers</span></article><article><small>Candidates</small><b>{result.candidate_count}</b><span>met evidence requirements</span></article><article><small>Evidence references</small><b>{result.evidence.length}</b><span>database chunk/page validated</span></article><article><small>Analysis duration</small><b>{result.duration_ms.toFixed(0)} ms</b><span>deterministic local processing</span></article></div>
        {!result.candidate_count && <div className="gap-empty-result"><CircleHelp size={17}/><p>{result.summary}</p><small>Try selecting more eligible papers or a lower minimum evidence count. No placeholder candidates are shown.</small></div>}
        {!!result.candidate_count && <div className="gap-viz-grid"><Panel title="Candidate categories" subtitle="Computed from this discovery run"><div className="gap-category-bars">{categoriesInResult.map(([category, count]) => <div key={category}><span>{labelFor(category)}</span><i><b style={{ width: `${count / maxCategoryCount * 100}%` }}/></i><strong>{count}</strong></div>)}</div></Panel><Panel title="Priority scores" subtitle="Heuristic ranking, not probability"><div className="gap-priority-bars">{result.candidates.slice(0, 12).map(candidate => <button key={candidate.candidate_id} type="button" title={candidate.title} onClick={() => setSelectedCandidateId(candidate.candidate_id)}><i style={{ height: `${Math.max(8, candidate.priority_score)}%` }}/><span>{Math.round(candidate.priority_score)}</span></button>)}</div></Panel></div>}
        {!!result.candidate_count && <Panel title="Candidate-to-paper evidence map" subtitle="Lines connect each candidate to papers with supporting passages."><CandidatePaperMap candidates={result.candidates}/></Panel>}
        {!!result.candidate_count && <div className="gap-results-grid"><Panel title="Ranked candidates" subtitle={`${candidates.length} shown · scores are heuristic priorities`}>
          <div className="gap-result-tools"><label><Search size={13}/><input placeholder="Search candidates or concepts" value={search} onChange={event => setSearch(event.target.value)}/></label><select value={filterCategory} onChange={event => setFilterCategory(event.target.value)}><option value="all">All categories</option>{CATEGORIES.map(([key, label]) => <option key={key} value={key}>{label}</option>)}</select><select value={sort} onChange={event => setSort(event.target.value)}><option value="priority">Priority</option><option value="title">Title</option><option value="category">Category</option></select></div>
          <div className="gap-candidate-list">{candidates.map((candidate, index) => <button type="button" key={candidate.candidate_id} onClick={() => setSelectedCandidateId(candidate.candidate_id)} className={`gap-candidate-row ${selectedCandidate?.candidate_id === candidate.candidate_id ? 'active' : ''}`}><span className="gap-rank">{index + 1}</span><span className="gap-candidate-row-body"><b>{candidate.title}</b><small>{labelFor(candidate.category)} · {candidate.related_papers.length} paper(s) · {candidate.evidence_ids.length} source passage(s) · {candidate.classification.replaceAll('_', ' ')}</small></span><strong>{candidate.priority_score.toFixed(1)}</strong></button>)}</div>
        </Panel>
        <Panel title="Candidate details" subtitle={selectedCandidate ? labelFor(selectedCandidate.category) : 'Select a candidate'}>
          {!selectedCandidate ? <div className="gap-muted">Select a candidate to inspect its sources and score.</div> : <article className="gap-detail">
            <div className="gap-detail-heading"><span>{labelFor(selectedCandidate.category)}</span><b>{selectedCandidate.priority_score.toFixed(1)} <small>/ 100 heuristic</small></b></div><h3>{selectedCandidate.title}</h3><p>{selectedCandidate.description}</p>
            <div className="gap-classification"><b>{selectedCandidate.classification.replaceAll('_', ' ')}</b><span>Evidence scope: {selectedCandidate.evidence_scope.paper_count} supporting paper(s) of {selectedCandidate.evidence_scope.selected_corpus_size} selected. No global literature search.</span><small>{selectedCandidate.evidence_strength_note}</small></div>
            <h4>Supporting observations</h4><ul className="gap-observations">{selectedCandidate.supporting_observations.map((item,index)=><li key={`${item.document_id}-${index}`}><b>{item.classification.replaceAll('_', ' ')}</b><p>{item.text}</p><small>{item.section.replaceAll('_', ' ')}</small></li>)}</ul>
            <h4>Suggested research question <small>(system-generated suggestion)</small></h4><p>{selectedCandidate.suggested_research_question}</p><h4>Suggested investigation direction <small>(not a source finding)</small></h4><p>{selectedCandidate.suggested_investigation_direction}</p>
            {!!selectedCandidate.related_concepts.length && <><h4>Related concepts</h4><div className="gap-chip-list">{selectedCandidate.related_concepts.map((item,index)=><span key={`${item.name}-${index}`}>{item.name}{item.document_frequency != null ? ` · ${item.document_frequency}/${result.papers_analyzed} papers` : ''}</span>)}</div></>}
            {!!selectedCandidate.related_topics.length && <><h4>Related topics from a compatible saved analysis</h4><div className="gap-chip-list">{selectedCandidate.related_topics.map(item=><span key={item.topic_id}>{item.label}</span>)}</div></>}
            {!!selectedCandidate.evidence_ids.length && <><h4>Source passages</h4><EvidenceCards ids={selectedCandidate.evidence_ids} byId={evidenceById}/></>}
            {!!(selectedCandidate.comparison_context || []).length && <div className="gap-comparison-context"><h4>Prior comparison context <small>(AI-generated; not primary evidence or score input)</small></h4>{selectedCandidate.comparison_context.map((item,index)=><article key={`${item.comparison_run_id}-${index}`}><b>{item.dimension} · {item.relation}</b><p>{item.statement}</p><small>{item.label}</small><EvidenceCards ids={item.evidence_ids} byId={evidenceById} kind="Underlying source passage; comparison statement remains secondary context"/></article>)}</div>}
            {!!selectedCandidate.contextual_evidence_ids.length && <><h4>Semantically related context <small>(not automatically supporting)</small></h4><EvidenceCards ids={selectedCandidate.contextual_evidence_ids} byId={evidenceById} kind="Related passage; human review required"/></>}
            <h4>Potential counterevidence <small>(review prompt, not a verified contradiction)</small></h4><p>{selectedCandidate.counterevidence_scope || 'Counterevidence is limited to retrieved passages in other selected papers.'}</p>{selectedCandidate.potential_contradictory_evidence_ids.length ? <EvidenceCards ids={selectedCandidate.potential_contradictory_evidence_ids} byId={evidenceById} kind="Potential counterevidence"/> : <p className="gap-muted">No potentially qualifying passage was retrieved from other selected papers. This does not establish that counterevidence is absent from the wider literature.</p>}
            <h4>Related papers</h4><ul className="gap-paper-list">{selectedCandidate.related_papers.map(item=><li key={item.document_id}>{item.title}<small>{item.document_id}</small></li>)}</ul>
            <ScoreDetails breakdown={selectedCandidate.score_breakdown}/><ul className="gap-limitations">{selectedCandidate.limitations_and_uncertainty.map(item=><li key={item}>{item}</li>)}</ul>
          </article>}
        </Panel></div>}
        <div className="gap-method-note"><ShieldAlert size={14}/><span>{result.summary} Extraction mode: {result.llm_refinement.message || 'deterministic only'}{result.prerequisite_runs?.comparison_claims_are_secondary_context_only ? ' Prior AI comparison claims were not treated as primary evidence.' : ''}</span></div>
      </>}
      {run.is_stale && <div className="gap-warning"><AlertTriangle size={14}/>The selected source data changed after this run. Run discovery again to refresh candidates.</div>}
    </>}
    <Panel title="Saved discovery runs" subtitle="Stored candidates are tied to source fingerprints and marked stale when source data changes." action={<button className="gap-icon-button" type="button" onClick={loadWorkspace} aria-label="Refresh run history"><RefreshCw size={13}/></button>}>
      {loading ? <div className="gap-muted" role="status">Loading saved research-gap runs…</div> : error ? <div className="gap-muted" role="alert">Saved research-gap runs could not be loaded. Retry loading to check again.</div> : !history.length ? <div className="gap-muted">No saved research-gap runs yet.</div> : <div className="gap-history">{history.map(item=><button key={item.run_id} type="button" onClick={() => openSavedRun(item.run_id)} className={run?.run_id === item.run_id ? 'active' : ''}><b>{item.status.replaceAll('_', ' ')}</b><small>{item.papers_analyzed} papers · {new Date(item.created_at).toLocaleString()}</small><span>{item.summary?.candidate_count ?? '—'} candidates{item.is_stale ? ' · stale' : ''}</span></button>)}</div>}
    </Panel>
  </div>
}
