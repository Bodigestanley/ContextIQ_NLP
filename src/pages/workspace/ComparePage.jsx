import { useEffect, useMemo, useRef, useState } from 'react'
import { ArrowDown, ArrowUp, Check, GitCompareArrows, Minus, Plus, Scale, Sparkles, Target } from 'lucide-react'
import { demoDocuments } from '../../data/demoData.js'
import { DemoNotice, EmptyState, PageIntro, Panel, StatusBadge } from '../../components/workspace/WorkspaceUI.jsx'
import { apiErrorMessage, comparisonApi } from '../../services/documentsApi.js'
import { requireItems, retryAfterMs } from '../../services/apiErrors.js'
import { hasWorkspacePreference, readWorkspacePreference, useWorkspacePreference } from '../../services/workspacePreferences.js'

const comparisons = {
  'paper-01': { objective: 'Improve knowledge-intensive language tasks by combining generation with external retrieval.', method: 'Retriever + generator architecture; retrieved passages condition model output.', findings: 'Adding non-parametric memory can improve factual performance and provide more inspectable evidence.', keywords: ['retrieval', 'generation', 'knowledge access', 'language models'] },
  'paper-02': { objective: 'Build a sequence transduction model without recurrent or convolutional layers.', method: 'Self-attention encoder and decoder with positional representations.', findings: 'Attention-only models can achieve strong translation quality with parallelizable training.', keywords: ['attention', 'transformer', 'translation', 'sequence modeling'] },
  'paper-03': { objective: 'Organize graph neural network methods and identify application patterns.', method: 'Taxonomy and literature survey across graph representation models.', findings: 'Message passing and graph structure are recurring foundations across surveyed techniques.', keywords: ['graphs', 'message passing', 'representation learning', 'survey'] },
  'paper-04': { objective: 'Frame the capabilities and societal implications of foundation models.', method: 'Interdisciplinary analysis of model development, deployment, and impact.', findings: 'Broad capabilities introduce both new opportunities and risks across the lifecycle.', keywords: ['foundation models', 'risk', 'societal impact', 'governance'] },
  'paper-05': { objective: 'Improve language understanding through bidirectional transformer pre-training.', method: 'Masked language modeling with a next-sentence prediction objective.', findings: 'Pre-trained representations transfer effectively to a range of language tasks.', keywords: ['BERT', 'pre-training', 'language understanding', 'transformers'] },
  'paper-06': { objective: 'Evaluate prompt tuning as a parameter-efficient alternative to full model tuning.', method: 'Optimize soft prompt embeddings while keeping the language model frozen.', findings: 'Prompt tuning becomes increasingly competitive as model scale grows.', keywords: ['prompt tuning', 'parameter efficiency', 'few-shot', 'language models'] },
}

const fields = [['Research objective', 'objective', Target], ['Methodology', 'method', GitCompareArrows], ['Illustrative findings', 'findings', Sparkles]]

export default function ComparePage() {
  const [candidates, setCandidates] = useState([])
  const [actualSelected, setActualSelected] = useWorkspacePreference('compare.documentIds', [])
  const hadSavedSelection = useRef(hasWorkspacePreference('compare.documentIds'))
  const [activeComparisonId, setActiveComparisonId] = useWorkspacePreference('compare.activeRunId', '')
  const [actualLoading, setActualLoading] = useState(false)
  const [actualWorkspaceLoading, setActualWorkspaceLoading] = useState(true)
  const [actualError, setActualError] = useState('')
  const [includeAiSynthesis, setIncludeAiSynthesis] = useWorkspacePreference('compare.includeAiSynthesis', false)
  const [activeComparison, setActiveComparison] = useState(null)
  const [comparisonHistory, setComparisonHistory] = useState([])
  const [candidateSearch, setCandidateSearch] = useWorkspacePreference('compare.candidateSearch', '')
  const loadController = useRef(null)
  const [selected, setSelected] = useWorkspacePreference('compare.sampleSelection', ['paper-01', 'paper-02'])
  const papers = useMemo(() => selected.map(id => demoDocuments.find(document => document.id === id)).filter(Boolean), [selected])
  const common = papers.length > 1 ? papers.map(paper => comparisons[paper.id].keywords).reduce((a, b) => a.filter(keyword => b.includes(keyword))) : []

  async function loadActual() {
    loadController.current?.abort()
    const controller = new AbortController()
    loadController.current = controller
    setActualWorkspaceLoading(true)
    try {
      const [candidateData, historyData] = await Promise.all([
        comparisonApi.candidates({ signal: controller.signal }),
        comparisonApi.list({ signal: controller.signal }),
      ])
      if (controller.signal.aborted) return
      const rows = requireItems(candidateData, 'comparison readiness')
      const history = requireItems(historyData, 'saved comparisons')
      setCandidates(rows)
      setComparisonHistory(history)
      setActualError('')
      setActualSelected(previous => hadSavedSelection.current ? previous.filter(id => rows.some(row => row.document_id === id && row.eligible)) : [])
      hadSavedSelection.current = true
      const active = history.find(item => item.comparison_id === readWorkspacePreference('compare.activeRunId', '')) || history.find(item => ['queued', 'processing'].includes(item?.status) && item?.comparison_id)
      if (active) {
        const current = await comparisonApi.get(active.comparison_id, { signal: controller.signal })
        if (!controller.signal.aborted) setActiveComparison(current)
      } else setActiveComparisonId('')
    } catch (error) {
      if (!controller.signal.aborted) setActualError(apiErrorMessage(error))
    } finally {
      if (!controller.signal.aborted) setActualWorkspaceLoading(false)
    }
  }

  useEffect(() => {
    loadActual()
    return () => loadController.current?.abort()
  }, [])
  useEffect(() => { if (activeComparison?.comparison_id) setActiveComparisonId(activeComparison.comparison_id) }, [activeComparison?.comparison_id, setActiveComparisonId])
  useEffect(() => {
    if (!activeComparison || !['queued', 'processing'].includes(activeComparison.status)) return undefined
    const controller = new AbortController()
    let active = true
    let inFlight = false
    let delay = 2500
    let timer
    const poll = async () => {
      if (document.visibilityState !== 'visible') { timer = window.setTimeout(poll, 5000); return }
      if (!active || inFlight) return
      inFlight = true
      try {
        const next = await comparisonApi.get(activeComparison.comparison_id, { signal: controller.signal })
        if (!active) return
        if (!next || next.comparison_id !== activeComparison.comparison_id || !['queued', 'processing', 'completed', 'failed'].includes(next.status)) {
          throw new Error('The comparison response was incomplete. Refresh saved comparisons and try again.')
        }
        setActiveComparison(next)
        setActualError('')
        if (['queued', 'processing'].includes(next.status)) delay = 2500
        else setComparisonHistory(previous => [next, ...previous.filter(item => item.comparison_id !== next.comparison_id)])
      } catch (error) {
        if (active && !controller.signal.aborted) { setActualError(apiErrorMessage(error)); delay = Math.max(Math.min(delay * 2, 15000), retryAfterMs(error)) }
      } finally {
        inFlight = false
        if (active && !controller.signal.aborted && ['queued', 'processing'].includes(activeComparison.status)) timer = window.setTimeout(poll, delay)
      }
    }
    timer = window.setTimeout(poll, delay)
    return () => { active = false; window.clearTimeout(timer); controller.abort() }
  }, [activeComparison?.comparison_id, activeComparison?.status])

  async function startActualComparison() {
    setActualLoading(true); setActualError('')
    try {
      const created = await comparisonApi.create(actualSelected, includeAiSynthesis)
      setActiveComparison(created)
      setActiveComparisonId(created.comparison_id)
      setComparisonHistory(previous => [created, ...previous])
    } catch (error) { setActualError(apiErrorMessage(error)) }
    finally { setActualLoading(false) }
  }

  async function rerunComparison(item) {
    const ids = item?.document_ids || []
    if (ids.length < 2) return
    setActualSelected(ids)
    setActualLoading(true)
    setActualError('')
    try {
      const created = await comparisonApi.create(ids, true)
      setActiveComparison(created)
      setActiveComparisonId(created.comparison_id)
      setComparisonHistory(previous => [created, ...previous])
    } catch (error) { setActualError(apiErrorMessage(error)) }
    finally { setActualLoading(false) }
  }

  const visibleCandidates = candidates.filter(candidate => candidate.title.toLowerCase().includes(candidateSearch.toLowerCase()))
  const paperNamesFor = item => item.papers?.map(paper => paper.title).filter(Boolean).join(' · ') || (item.document_ids || []).map(id => candidates.find(candidate => candidate.document_id === id)?.title || `Paper ${id}`).join(' · ') || 'Paper details unavailable'

  function toggle(id) {
    setSelected(previous => previous.includes(id) ? previous.filter(value => value !== id) : [...previous, id])
  }

  return <div className="compare-page">
    <PageIntro eyebrow="SIDE-BY-SIDE REVIEW" title="Paper Comparison" description="Compare eligible uploaded papers using their stored analysis and indexed passages. An illustrative sample demo is available below."/>
    <DemoNotice>The sample comparison below uses built-in demo papers only. It does not read or compare uploaded documents.</DemoNotice>
    <Panel title="Compare uploaded research papers" subtitle="Structured metadata, NLP and source comparisons are saved before optional local Qwen synthesis">
      <div className="actual-compare-controls">
        <input aria-label="Search uploaded documents" placeholder="Search your documents" value={candidateSearch} onChange={event => setCandidateSearch(event.target.value)}/>
        <span>{actualWorkspaceLoading ? 'Loading paper readiness…' : `${actualSelected.length}/5 selected`}</span>
      </div>
      {actualError && <p className="actual-compare-error" role="alert">{actualError}</p>}
      {actualWorkspaceLoading ? <div className="docs-loading" role="status">Loading eligible research papers…</div> : actualError && !candidates.length ? <EmptyState Icon={AlertTriangle} title="Could not load comparison readiness" text={actualError} action={<button className="ws-button ws-button-ghost" type="button" onClick={loadActual}>Retry loading</button>}/> : visibleCandidates.length === 0 ? <EmptyState Icon={GitCompareArrows} title="No uploaded documents found" text="Upload at least two research papers and complete an NLP analysis for each."/> : <div className="actual-compare-candidates">{visibleCandidates.map(candidate => <label className={`actual-compare-candidate ${actualSelected.includes(candidate.document_id) ? 'selected' : ''}`} key={candidate.document_id}>
        <input type="checkbox" disabled={!candidate.eligible || (!actualSelected.includes(candidate.document_id) && actualSelected.length >= 5)} checked={actualSelected.includes(candidate.document_id)} onChange={() => setActualSelected(previous => previous.includes(candidate.document_id) ? previous.filter(id => id !== candidate.document_id) : [...previous, candidate.document_id])}/>
        <span><b>{candidate.title}</b><small>{candidate.authors || 'Authors: Not available'} · {candidate.year || 'Year: Not available'} · {candidate.page_count} pages</small>{!candidate.eligible && <small className="ineligible-reason">Unavailable: {candidate.reason}</small>}</span>
      </label>)}</div>}
      <div className="actual-compare-actions"><button className="ws-button ws-button-primary" disabled={actualSelected.length < 2 || actualLoading} onClick={startActualComparison}>{actualLoading ? 'Starting…' : 'Compare selected papers'}</button><label className="comparison-ai-toggle"><input type="checkbox" checked={includeAiSynthesis} onChange={event => setIncludeAiSynthesis(event.target.checked)}/><span>Also request local Qwen synthesis</span><small>Optional; may take a few minutes on CPU</small></label><small>2–5 papers; current extracted text and completed NLP analyses are required. Similarity can be unavailable when embeddings are missing.</small></div>
      {activeComparison && <section className="actual-compare-result" aria-live="polite">
        <div className="comparison-result-heading"><div><h4>Comparison {activeComparison.status}</h4><small>Elapsed {activeComparison.elapsed_time_ms == null ? 'unavailable' : `${(activeComparison.elapsed_time_ms / 1000).toFixed(1)} s`} · structured {activeComparison.structured_duration_ms == null ? 'pending' : `${(activeComparison.structured_duration_ms / 1000).toFixed(2)} s`}</small></div><StatusBadge status={activeComparison.is_stale ? 'stale' : activeComparison.structured_status || activeComparison.status}/></div>
        {activeComparison.is_stale && <div className="compare-stale-warning" role="status"><p>{activeComparison.historical_note || 'This saved comparison uses older input data. Its original result and evidence remain available.'}</p><button className="ws-button ws-button-primary" type="button" disabled={actualLoading || (activeComparison.document_ids || []).some(id => !candidates.some(candidate => candidate.document_id === id && candidate.eligible))} onClick={() => rerunComparison(activeComparison)}>{actualLoading ? 'Starting…' : 'Rerun with current inputs'}</button></div>}
        {['queued', 'processing'].includes(activeComparison.status) && <p role="status">{activeComparison.structured_status === 'processing' ? 'Building structured metadata, NLP, similarity and source evidence…' : activeComparison.ai_synthesis?.status === 'processing' ? 'Structured results are saved. Local Qwen synthesis is running on bounded passages…' : 'Comparison job is queued…'}</p>}
        {activeComparison.error_message && <p className="actual-compare-error">{activeComparison.error_message}</p>}
        {!!activeComparison.papers?.length && <div className="actual-compare-paper-grid">{activeComparison.papers.map(paper => <article key={paper.document_id}><h5>{paper.title}</h5><p>Authors: {paper.authors} · Year: {paper.year} · {paper.page_count} pages</p><p>Abstract: {paper.abstract}</p><p>Keywords: {paper.keywords.join(', ') || 'Not available'}</p></article>)}</div>}
        {!!activeComparison.pairwise_similarity?.length && <div className="comparison-similarity"><h5>Computed text similarity</h5><p>{activeComparison.similarity_interpretation}</p>{activeComparison.pairwise_similarity.map(pair => <article key={pair.document_a_id + pair.document_b_id}><b>{pair.document_a_title} ↔ {pair.document_b_title}</b><span>Keyword Jaccard {pair.keyword_jaccard ?? 'unavailable'} · TF-IDF cosine {pair.tfidf_cosine ?? 'unavailable'} · saved-vector cosine {pair.semantic_embedding_cosine ?? 'unavailable'}</span></article>)}</div>}
        {!!activeComparison.shared_keywords?.length && <p><b>Shared NLP keywords:</b> {activeComparison.shared_keywords.join(', ')}</p>}
        {!!activeComparison.shared_concepts?.length && <p><b>Shared NLP technical concepts:</b> {activeComparison.shared_concepts.join(', ')}</p>}
        {!!activeComparison.dimensions && <div className="comparison-dimensions"><h5>Evidence by comparison dimension</h5><div className="comparison-dimension-grid">{Object.entries(activeComparison.dimensions).map(([dimension, value]) => <article key={dimension}><b>{dimension.replaceAll('_', ' ')}</b>{value.papers.map(paper => { const title = activeComparison.papers.find(item => item.document_id === paper.document_id)?.title || paper.document_id; return <p key={paper.document_id}><strong>{title}</strong><span>{paper.status === 'evidence_found' ? `Evidence located: ${paper.evidence_ids.join(', ')}` : 'Not established from available evidence; this does not establish absence from the paper.'}</span></p> })}</article>)}</div></div>}
        {!!activeComparison.claims?.length && <div className="comparison-ai-results"><h5>AI-generated synthesis · source-validated, not semantic entailment verified</h5>{activeComparison.claims.map((claim, index) => <article className="actual-compare-claim" key={index}><b>{claim.dimension.replaceAll('_', ' ')} · {claim.relation} · {claim.claim_kind === 'explicit' ? 'Reported in passage' : 'Interpretation'}</b><p>{claim.statement}</p><small>Evidence: {claim.evidence_ids.map(id => { const item = activeComparison.evidence.find(entry => entry.evidence_id === id); return item ? `${id} — ${item.title}, pp. ${item.page_start ?? 'unknown'}${item.page_end && item.page_end !== item.page_start ? `–${item.page_end}` : ''}` : id }).join('; ')}</small></article>)}</div>}
        {activeComparison.ai_synthesis && <div className={`comparison-synthesis-status ${activeComparison.ai_synthesis.status}`}><b>AI synthesis: {activeComparison.ai_synthesis.status.replaceAll('_', ' ')}</b>{activeComparison.ai_synthesis.message && <p>{activeComparison.ai_synthesis.message}</p>}{activeComparison.ai_synthesis.failure_category && <small>Reason: {activeComparison.ai_synthesis.failure_category}. Structured results remain available.</small>}{activeComparison.ai_synthesis.status === 'unavailable' && <button className="ws-button ws-button-ghost" type="button" disabled={actualLoading} onClick={() => rerunComparison(activeComparison)}>Retry with optional AI</button>}</div>}
        {!!activeComparison.evidence?.length && <details><summary>Inspect retrieved passages ({activeComparison.evidence.length})</summary>{activeComparison.evidence.map(item => <blockquote key={item.evidence_id}><b>{item.evidence_id} — {item.title}, pp. {item.page_start ?? 'unknown'}{item.page_end && item.page_end !== item.page_start ? `–${item.page_end}` : ''}</b><p>{item.passage}</p></blockquote>)}</details>}
        {activeComparison.insufficient_evidence && <p>Insufficient evidence was available for supported comparison claims.</p>}
        {!!activeComparison.missing_fields?.length && <details><summary>Metadata unavailable ({activeComparison.missing_fields.length})</summary><ul>{activeComparison.missing_fields.map((item, index) => <li key={`${item.document_id}-${item.field}-${index}`}>{activeComparison.papers.find(paper => paper.document_id === item.document_id)?.title || item.document_id}: {item.field} — {item.provenance || 'unavailable'}</li>)}</ul></details>}
      </section>}
      {!!comparisonHistory.length && <div className="actual-compare-history"><b>Saved comparisons</b><div>{comparisonHistory.map(item => <button key={item.comparison_id} className={activeComparison?.comparison_id === item.comparison_id ? 'active' : ''} onClick={async () => { try { setActiveComparison(await comparisonApi.get(item.comparison_id)) } catch (error) { setActualError(apiErrorMessage(error)) } }}><StatusBadge status={item.status}/><span>{paperNamesFor(item)}{item.is_stale && <small className="compare-stale-label">Historical result · source inputs changed</small>}</span><time>{item.created_at ? new Date(item.created_at).toLocaleString() : 'Date unavailable'}</time><b>Open</b></button>)}</div></div>}
    </Panel>
    <details className="compare-demo-disclosure"><summary><span><b>Illustrative sample comparison</b><small>Built-in examples only. This demo does not use uploaded documents.</small></span><span>Open demo</span></summary><div className="compare-demo-content">
    <section className="ws-panel compare-picker"><div className="ws-panel-head"><div><h3>Select sample papers</h3><p>Choose two or more illustrative demo records.</p></div><span className="compare-selected-count">{selected.length} selected</span></div><div className="compare-paper-picker">{demoDocuments.map(document => <label className={`compare-paper-option ${selected.includes(document.id) ? 'selected' : ''}`} key={document.id}><input type="checkbox" checked={selected.includes(document.id)} onChange={() => toggle(document.id)}/><span className="check-square"><Check size={12}/></span><span className="compare-option-icon">{selected.includes(document.id) ? <Check size={15}/> : <Plus size={15}/>}</span><span><b>{document.title}</b><small>{document.category} · {document.year}</small></span></label>)}</div></section>
    {papers.length < 2 ? <div className="ws-panel compare-empty"><Scale size={24}/><b>Select at least two papers</b><p>Choose two or more sample records to view the illustrative comparison.</p></div> : <>
      <div className="compare-cards" style={{ '--compare-count': papers.length }}>{papers.map((paper, index) => <article className="compare-card" key={paper.id}><div className="compare-card-head"><span className={`compare-paper-number number-${index % 4}`}>0{index + 1}</span><span className="compare-sample-tag">SAMPLE PAPER</span></div><h3>{paper.title}</h3><p>{paper.authors} · {paper.year}</p><div className="compare-paper-meta"><span>{paper.category}</span><span>{paper.pages} pages</span></div>{fields.map(([label, key, Icon]) => <div className="compare-field" key={key}><span><Icon size={13}/>{label}</span><p>{comparisons[paper.id][key]}</p></div>)}<div className="compare-keywords"><span>SAMPLE KEYWORDS</span><div>{comparisons[paper.id].keywords.map(keyword => <i key={keyword}>{keyword}</i>)}</div></div></article>)}</div>
      <section className="ws-panel compare-synthesis"><div className="ws-panel-head"><div><h3>Sample similarities and differences</h3><p>Illustrative observations from built-in sample content only</p></div><span className="compare-synthesis-icon"><Scale size={17}/></span></div><div className="synthesis-grid"><div className="synthesis-column"><div className="synthesis-title"><span className="synthesis-same"><Check size={12}/></span><b>Shared sample themes</b></div>{common.length ? common.map(keyword => <span className="synthesis-item common" key={keyword}><Check size={13}/>{keyword}</span>) : <p className="synthesis-empty">No shared sample keywords. Related themes may still be present in these examples.</p>}<span className="synthesis-item common"><Check size={13}/>Both examples address language model capabilities.</span></div><div className="synthesis-column"><div className="synthesis-title"><span className="synthesis-diff"><GitCompareArrows size={13}/></span><b>Sample approaches</b></div><span className="synthesis-item"><ArrowDown size={13}/>{papers[0].title.split(':')[0]} focuses on {comparisons[papers[0].id].keywords[0]}.</span><span className="synthesis-item"><ArrowUp size={13}/>{papers[1].title.split(':')[0]} focuses on {comparisons[papers[1].id].keywords[0]}.</span><span className="synthesis-item"><Minus size={13}/>Methods and evaluation contexts vary by sample paper.</span></div></div><div className="ws-demo-caption">Sample-only illustration — no uploaded documents were read or compared</div></section>
    </>}
    </div></details>
  </div>
}
