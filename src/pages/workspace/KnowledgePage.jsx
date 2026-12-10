import { useEffect, useMemo, useRef, useState } from 'react'
import { AlertTriangle, ArrowDownWideNarrow, BookOpenText, Check, ChevronDown, ChevronUp, CircleHelp, GitBranch, LoaderCircle, Network, Play, RefreshCw, Search, Sparkles, Users, ZoomIn, ZoomOut } from 'lucide-react'
import { EmptyState, PageIntro, Panel, StatusBadge } from '../../components/workspace/WorkspaceUI.jsx'
import { apiErrorMessage, knowledgeApi } from '../../services/documentsApi.js'
import { requireItems, retryAfterMs } from '../../services/apiErrors.js'
import { hasWorkspacePreference, readWorkspacePreference, useWorkspacePreference } from '../../services/workspacePreferences.js'
import '../../styles/knowledge.css'

const evidencePage = evidence => {
  if (!evidence) return 'page unavailable'
  if (evidence.page_start == null) return 'page unavailable'
  return evidence.page_end && evidence.page_end !== evidence.page_start
    ? `pp. ${evidence.page_start}–${evidence.page_end}`
    : `p. ${evidence.page_start}`
}

function EvidenceList({ ids = [], evidenceById }) {
  const rows = ids.map(id => evidenceById.get(id)).filter(Boolean)
  if (!rows.length) return <p className="knowledge-muted">No page-linked passage was available.</p>
  return <div className="knowledge-evidence-list">{rows.map(item => <article key={item.evidence_id}>
    <div><b>{item.document_title}</b><span>{evidencePage(item)}</span></div>
    <small>{item.document_id} · chunk {item.chunk_id}</small>
    <p>{item.excerpt}</p>
  </article>)}</div>
}

function KnowledgeGraph({ graph, concepts, documents, evidenceById }) {
  const [zoom, setZoom] = useWorkspacePreference('knowledge.graph.zoom', 1)
  const [pan, setPan] = useWorkspacePreference('knowledge.graph.pan', { x: 0, y: 0 })
  const [viewBox, setViewBox] = useWorkspacePreference('knowledge.graph.viewBox', '0 0 1000 650')
  const [drag, setDrag] = useState(null)
  const [selectedNodeId, setSelectedNodeId] = useWorkspacePreference('knowledge.graph.selectedNodeId', null)
  const [edgeFilter, setEdgeFilter] = useWorkspacePreference('knowledge.graph.edgeFilter', 'all')
  const [nodeFilter, setNodeFilter] = useWorkspacePreference('knowledge.graph.nodeFilter', 'all')
  const [documentFilter, setDocumentFilter] = useWorkspacePreference('knowledge.graph.documentFilter', 'all')
  const [nodeSearch, setNodeSearch] = useWorkspacePreference('knowledge.graph.nodeSearch', '')
  const [sharedOnly, setSharedOnly] = useWorkspacePreference('knowledge.graph.sharedOnly', false)
  const [conceptNodeLimit, setConceptNodeLimit] = useWorkspacePreference('knowledge.graph.conceptLimit', 24)
  const svgRef = useRef(null)
  const nodes = graph?.nodes || []
  const edges = graph?.edges || []
  const selectedNode = nodes.find(node => node.id === selectedNodeId) || null
  const setSelectedNode = node => setSelectedNodeId(node?.id || null)
  const query = nodeSearch.trim().toLocaleLowerCase()
  const visibleNodes = useMemo(() => {
    const sharedNodeIds = concepts.filter(item => item.document_frequency > 1).slice(0, Math.ceil(conceptNodeLimit * 0.75)).map(item => item.id)
    const specificNodeIds = concepts.filter(item => item.document_frequency === 1).slice(0, Math.floor(conceptNodeLimit * 0.25)).map(item => item.id)
    const selectedConceptIds = new Set(conceptNodeLimit >= concepts.length ? concepts.map(item => item.id) : [...sharedNodeIds, ...specificNodeIds])
    return nodes.filter(node => {
      if (node.node_type === 'concept' && !query && !selectedConceptIds.has(node.id)) return false
      if (nodeFilter !== 'all' && node.node_type !== nodeFilter) return false
      if (documentFilter !== 'all' && node.node_type === 'concept' && !concepts.find(item => item.id === node.id)?.document_ids.includes(documentFilter)) return false
      if (node.node_type === 'document' && documentFilter !== 'all' && node.document_id !== documentFilter) return false
      if (sharedOnly && node.node_type === 'concept' && node.document_frequency < 2) return false
      return !query || node.label.toLocaleLowerCase().includes(query)
    })
  }, [nodes, concepts, conceptNodeLimit, query, nodeFilter, documentFilter, sharedOnly])
  const positions = useMemo(() => {
    const result = new Map()
    const papers = visibleNodes.filter(node => node.node_type === 'document')
    const conceptNodes = visibleNodes.filter(node => node.node_type === 'concept')
    const corpus = visibleNodes.find(node => node.node_type === 'corpus')
    if (corpus) result.set(corpus.id, { x: 500, y: 325 })
    papers.forEach((node, index) => {
      const angle = (Math.PI * 2 * index / Math.max(1, papers.length)) - Math.PI / 2
      result.set(node.id, { x: 500 + Math.cos(angle) * 160, y: 325 + Math.sin(angle) * 130 })
    })
    conceptNodes.forEach((node, index) => {
      const angle = (Math.PI * 2 * index / Math.max(1, conceptNodes.length)) - Math.PI / 2
      result.set(node.id, { x: 500 + Math.cos(angle) * 375, y: 325 + Math.sin(angle) * 255 })
    })
    return result
  }, [visibleNodes])
  const visibleEdges = useMemo(() => {
    const visibleNodeIds = new Set(visibleNodes.map(node => node.id))
    return edges.filter(edge => (edgeFilter === 'all' || edge.relationship_type === edgeFilter) && visibleNodeIds.has(edge.source) && visibleNodeIds.has(edge.target))
  }, [edges, edgeFilter, visibleNodes])
  const selectedConcept = selectedNode?.node_type === 'concept' ? concepts.find(item => item.id === selectedNode.id) : null
  const selectedPaper = selectedNode?.node_type === 'document' ? documents.find(item => item.document_id === selectedNode.document_id) : null
  const selectedConnections = selectedNode ? edges.filter(edge => edge.source === selectedNode.id || edge.target === selectedNode.id) : []
  const nodeById = useMemo(() => new Map(nodes.map(node => [node.id, node])), [nodes])
  const [viewX, viewY, viewWidth, viewHeight] = viewBox.split(' ').map(Number)

  function fitToView() {
    const points = visibleNodes.map(node => positions.get(node.id)).filter(Boolean)
    if (!points.length) return
    const minX = Math.min(...points.map(point => point.x)); const maxX = Math.max(...points.map(point => point.x))
    const minY = Math.min(...points.map(point => point.y)); const maxY = Math.max(...points.map(point => point.y))
    const pad = 85
    setViewBox(`${Math.max(0, minX - pad)} ${Math.max(0, minY - pad)} ${Math.min(1000, maxX - minX + 2 * pad)} ${Math.min(650, maxY - minY + 2 * pad)}`)
    setZoom(1); setPan({ x: 0, y: 0 })
  }

  function beginPan(event) {
    if (event.target !== svgRef.current && !event.target.classList?.contains('knowledge-graph-background')) return
    event.currentTarget.setPointerCapture(event.pointerId)
    setDrag({ x: event.clientX, y: event.clientY, panX: pan.x, panY: pan.y })
  }
  function movePan(event) {
    if (!drag) return
    setPan({ x: drag.panX + event.clientX - drag.x, y: drag.panY + event.clientY - drag.y })
  }

  if (!graph || !nodes.length) return <EmptyState Icon={Network} title="Knowledge graph is unavailable" text="A graph appears after an extraction run produces evidence-supported relationships."/>
  return <div className="knowledge-graph-layout">
    <div className="knowledge-graph-toolbar">
      <label>Find node<input aria-label="Search graph nodes" placeholder="Search graph" value={nodeSearch} onChange={event => setNodeSearch(event.target.value)}/></label>
      <label>Node type<select value={nodeFilter} onChange={event => setNodeFilter(event.target.value)}><option value="all">All nodes</option><option value="concept">Concepts</option><option value="document">Papers</option><option value="corpus">Corpus</option></select></label>
      <label>Concept display<select value={conceptNodeLimit >= concepts.length ? 'all' : conceptNodeLimit} onChange={event => setConceptNodeLimit(event.target.value === 'all' ? concepts.length : Number(event.target.value))}><option value="24">Balanced 24</option><option value="48">Balanced 48</option><option value="all">All concepts</option></select></label>
      <label>Paper<select value={documentFilter} onChange={event => setDocumentFilter(event.target.value)}><option value="all">All papers</option>{documents.map(doc => <option key={doc.document_id} value={doc.document_id}>{doc.title}</option>)}</select></label>
      <label className="knowledge-graph-shared"><input type="checkbox" checked={sharedOnly} onChange={event => setSharedOnly(event.target.checked)}/> Shared concepts</label>
      <label>Relationship<select value={edgeFilter} onChange={event => setEdgeFilter(event.target.value)}><option value="all">All types</option><option value="shared_across_papers">Shared across papers</option><option value="co_occurs_with">Co-occurs in a sentence</option><option value="mentioned_in">Mentioned in paper</option><option value="methodology_context_mention">Methodology context mention</option></select></label>
      <button type="button" onClick={() => setZoom(value => Math.min(1.8, value + 0.15))} aria-label="Zoom in"><ZoomIn size={14}/></button>
      <button type="button" onClick={() => setZoom(value => Math.max(0.55, value - 0.15))} aria-label="Zoom out"><ZoomOut size={14}/></button>
      <button type="button" onClick={fitToView}>Fit to view</button>
      <button type="button" onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }); setViewBox('0 0 1000 650') }}>Reset view</button>
      <span>Showing {visibleNodes.length}/{graph.node_count} nodes · {visibleEdges.length}/{graph.edge_count} edges{graph.nodes_truncated || graph.edges_truncated ? ' · graph subset capped' : ''}</span>
    </div>
    <div className="knowledge-graph-canvas">
      <svg ref={svgRef} viewBox={viewBox} role="img" aria-label="Evidence-backed cross-paper concept graph" onPointerDown={beginPan} onPointerMove={movePan} onPointerUp={() => setDrag(null)} onPointerCancel={() => setDrag(null)}>
        <rect className="knowledge-graph-background" width="1000" height="650"/>
        <g transform={`translate(${pan.x} ${pan.y}) translate(${viewX + viewWidth / 2} ${viewY + viewHeight / 2}) scale(${zoom}) translate(${-viewX - viewWidth / 2} ${-viewY - viewHeight / 2})`}>
          {visibleEdges.map((edge, index) => {
            const source = positions.get(edge.source); const target = positions.get(edge.target)
            if (!source || !target) return null
            return <g key={`${edge.source}:${edge.target}:${edge.relationship_type}:${index}`} className={`knowledge-edge edge-${edge.relationship_type}`}>
              <line x1={source.x} y1={source.y} x2={target.x} y2={target.y}/>
              <title>{edge.relationship_type.replaceAll('_', ' ')} · weight {edge.weight} · {edge.document_ids.length} papers</title>
            </g>
          })}
          {visibleNodes.map(node => {
            const point = positions.get(node.id); if (!point) return null
            const isDoc = node.node_type === 'document'; const isCorpus = node.node_type === 'corpus'
            const rx = isCorpus ? 60 : isDoc ? 58 : 50
            const label = node.label.length > 24 ? `${node.label.slice(0, 22)}…` : node.label
            return <g key={node.id} className={`knowledge-node node-${node.node_type} ${selectedNode?.id === node.id ? 'selected' : ''}`} transform={`translate(${point.x} ${point.y})`} role="button" tabIndex="0" aria-label={`${node.node_type}: ${node.label}`} onClick={() => setSelectedNode(node)} onKeyDown={event => { if (event.key === 'Enter' || event.key === ' ') setSelectedNode(node) }}>
              {isDoc ? <rect className="knowledge-node-shape" x={-rx} y={-23} width={rx * 2} height={46} rx={9}/> : <circle className="knowledge-node-shape" r={isCorpus ? 43 : 34}/>}
              <text textAnchor="middle" y={isDoc ? -2 : 3}>{label}</text>
              <text className="knowledge-node-meta" textAnchor="middle" y={isDoc ? 13 : 16}>{isCorpus ? `${documents.length} papers` : isDoc ? (node.category || 'paper') : `${node.document_frequency} papers`}</text>
            </g>
          })}
        </g>
      </svg>
      <div className="knowledge-graph-legend"><span><i className="legend-concept"/>Concept</span><span><i className="legend-document"/>Paper</span><span><i className="legend-corpus"/>Selected corpus</span></div>
    </div>
    <aside className="knowledge-node-details">
      {!selectedNode ? <p>Select a node to inspect its evidence.</p> : <><b>{selectedConcept?.normalized_name || selectedPaper?.title || selectedNode.label}</b><small>{selectedNode.node_type}{selectedConcept ? ` · ${selectedConcept.document_frequency} papers · ${selectedConcept.total_occurrences} occurrences` : selectedPaper ? ` · ${selectedPaper.page_count} pages` : ' · selected corpus'}</small>
        {selectedConcept && <><p>Observed aliases: {selectedConcept.surface_forms.join(' · ') || 'none recorded'}</p><p>Associated papers: {selectedConcept.document_ids.map(id => documents.find(doc => doc.document_id === id)?.title || id).join(' · ')}</p></>}
        {selectedPaper && <><p>Authors: {selectedPaper.authors || 'unavailable in saved NLP metadata'} · Year: {selectedPaper.publication_year ?? 'unavailable'} · Venue: {selectedPaper.journal_or_conference || 'unavailable'}</p><p>Document ID: {selectedPaper.document_id}</p><p>Detected NLP sections: {selectedPaper.detected_sections?.length ? selectedPaper.detected_sections.map(section => `${section.name}${section.page_start ? ` (pp. ${section.page_start}${section.page_end && section.page_end !== section.page_start ? `–${section.page_end}` : ''})` : ''}`).join(' · ') : 'none stored'}</p><small>Metadata is shown only when present in the saved NLP v2 output.</small></>}
        <b>Connected relationships ({selectedConnections.length})</b>{selectedConnections.slice(0, 8).map((edge, index) => { const otherId = edge.source === selectedNode.id ? edge.target : edge.source; return <div className="knowledge-connected-item" key={`${edge.relationship_type}:${otherId}:${index}`}><button type="button" className="knowledge-connection" onClick={() => setSelectedNode(nodeById.get(otherId))}>{nodeById.get(otherId)?.label || otherId}</button><small>{edge.relationship_type.replaceAll('_', ' ')} · {edge.document_ids.length} papers</small><EvidenceList ids={edge.evidence_ids.slice(0, 1)} evidenceById={evidenceById}/></div> })}
        {selectedConcept && <EvidenceList ids={selectedConcept.evidence_ids} evidenceById={evidenceById}/>}</>}
    </aside>
  </div>
}

export default function KnowledgePage() {
  const [candidates, setCandidates] = useState([])
  const [selectedIds, setSelectedIds] = useWorkspacePreference('knowledge.selectedIds', [])
  const hadSavedSelection = useRef(hasWorkspacePreference('knowledge.selectedIds'))
  const [history, setHistory] = useState([])
  const [run, setRun] = useState(null)
  const [graph, setGraph] = useState(null)
  const [activeRunId, setActiveRunId] = useWorkspacePreference('knowledge.activeRunId', '')
  const [search, setSearch] = useWorkspacePreference('knowledge.search', '')
  const [paperSearch, setPaperSearch] = useWorkspacePreference('knowledge.paperSearch', '')
  const [entitySearch, setEntitySearch] = useWorkspacePreference('knowledge.entitySearch', '')
  const [conceptScope, setConceptScope] = useWorkspacePreference('knowledge.conceptScope', 'all')
  const [sortBy, setSortBy] = useWorkspacePreference('knowledge.sortBy', 'relevance')
  const [expandedConcept, setExpandedConcept] = useWorkspacePreference('knowledge.expandedConcept', null)
  const [minDf, setMinDf] = useWorkspacePreference('knowledge.minDf', 1)
  const [maxConcepts, setMaxConcepts] = useWorkspacePreference('knowledge.maxConcepts', 100)
  const [includeLlm, setIncludeLlm] = useWorkspacePreference('knowledge.includeLlm', false)
  const [loading, setLoading] = useState(true)
  const [clockNow, setClockNow] = useState(Date.now())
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
      const [candidateData, runData] = await Promise.all([
        knowledgeApi.candidates({ signal: controller.signal }),
        knowledgeApi.runs({ signal: controller.signal }),
      ])
      if (controller.signal.aborted) return
      const rows = requireItems(candidateData, 'paper readiness')
      const history = requireItems(runData, 'saved knowledge runs')
      setCandidates(rows)
      setSelectedIds(previous => hadSavedSelection.current ? previous.filter(id => rows.some(row => row.document_id === id && row.eligible)) : rows.filter(row => row.eligible).map(row => row.document_id))
      hadSavedSelection.current = true
      setHistory(history)
      const active = history.find(item => item.run_id === readWorkspacePreference('knowledge.activeRunId', '')) || history.find(item => ['queued', 'processing'].includes(item?.status) && item?.run_id)
      if (active) {
        const selected = await knowledgeApi.run(active.run_id, { signal: controller.signal })
        const savedGraph = selected?.result ? await knowledgeApi.graph(active.run_id, { signal: controller.signal }) : null
        if (!controller.signal.aborted) { setRun(selected); setGraph(savedGraph) }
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
    if (!['queued', 'processing'].includes(run?.status)) return undefined
    const timer = window.setInterval(() => setClockNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [run?.status])
  useEffect(() => {
    if (!run?.run_id || !['queued', 'processing'].includes(run.status)) return undefined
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
        const next = await knowledgeApi.run(run.run_id, { signal: controller.signal })
        if (!active) return
        if (!next || next.run_id !== run.run_id || !['queued', 'processing', 'completed', 'completed_with_warnings', 'failed'].includes(next.status)) {
          throw new Error('The knowledge run response was incomplete. Refresh saved runs and try again.')
        }
        let savedGraph = null
        if (['completed', 'completed_with_warnings', 'failed'].includes(next.status)) {
          if (next.result) savedGraph = await knowledgeApi.graph(run.run_id, { signal: controller.signal })
          if (!active) return
          setHistory(previous => [{ ...next, summary: next.result ? {
            concept_count: next.result.concept_count,
            shared_concept_count: next.result.shared_concept_count,
            unique_concept_count: next.result.unique_concept_count,
            entity_count: next.result.entity_count,
          } : null }, ...previous.filter(item => item.run_id !== next.run_id)])
        } else {
          delay = 2500
        }
        setRun(next)
        setGraph(savedGraph)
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

  async function startExtraction() {
    setStarting(true); setError(''); setGraph(null)
    try {
      const queued = await knowledgeApi.extract({ document_ids: selectedIds, minimum_document_frequency: minDf, maximum_concepts: maxConcepts, include_llm_findings: includeLlm })
      const initial = { ...queued, result: null }
      setRun(initial)
      setHistory(previous => [{ ...queued, summary: null }, ...previous])
    } catch (err) { setError(apiErrorMessage(err)) }
    finally { setStarting(false) }
  }

  async function openRun(id) {
    setError('')
    try {
      const selected = await knowledgeApi.run(id)
      setRun(selected)
      setGraph(selected.result ? await knowledgeApi.graph(id) : null)
      setExpandedConcept(null)
    } catch (err) { setError(apiErrorMessage(err)) }
  }

  const result = run?.result
  const concepts = result?.concepts || []
  const evidenceById = useMemo(() => new Map((result?.evidence || []).map(item => [item.evidence_id, item])), [result?.evidence])
  const visibleConcepts = useMemo(() => {
    const query = search.trim().toLowerCase()
    const filtered = concepts.filter(item => {
      if (conceptScope === 'shared' && item.document_frequency < 2) return false
      if (conceptScope === 'unique' && item.document_frequency !== 1) return false
      return !query || item.normalized_name.includes(query) || item.surface_forms.some(value => value.toLowerCase().includes(query))
    })
    return filtered.sort((a, b) => sortBy === 'frequency' ? b.total_occurrences - a.total_occurrences : sortBy === 'papers' ? b.document_frequency - a.document_frequency : b.relevance_score - a.relevance_score)
  }, [concepts, search, conceptScope, sortBy])
  const visibleEntities = (result?.entities || []).filter(item => !entitySearch || item.name.toLowerCase().includes(entitySearch.toLowerCase()) || item.label.toLowerCase().includes(entitySearch.toLowerCase()))
  const eligible = candidates.filter(item => item.eligible)
  const visiblePapers = candidates.filter(item => !paperSearch.trim() || `${item.title} ${item.authors || ''} ${item.category || ''}`.toLowerCase().includes(paperSearch.trim().toLowerCase()))
  const allSelected = eligible.length > 0 && eligible.every(item => selectedIds.includes(item.document_id))

  function toggleDocument(id) { setSelectedIds(previous => previous.includes(id) ? previous.filter(item => item !== id) : [...previous, id]) }

  return <div className="knowledge-page">
    <PageIntro eyebrow="CROSS-PAPER ANALYSIS" title="Knowledge Discovery" description="Explore concepts and entities extracted from your selected papers, with links back to source passages." actions={<button className="ws-button ws-button-ghost" type="button" onClick={loadWorkspace}><RefreshCw size={14}/> Refresh corpus</button>}/>
    <div className="knowledge-scope-note"><CircleHelp size={15}/><span>Shared and unique describe only the selected papers. Co-occurrence is not causation; extracted entities and rule-matched findings need human review. This workspace does not identify research gaps or global novelty.</span></div>
    {error && <div className="knowledge-error" role="alert"><AlertTriangle size={15}/>{error}</div>}

    <Panel title="Choose research papers" subtitle="Only documents with current text, completed NLP, and a current semantic index are eligible" action={<span className="knowledge-selection-count">{loading ? 'Loading paper readiness…' : `${selectedIds.length} selected · ${eligible.length} eligible`}</span>}>
      {loading ? <div className="knowledge-loading" role="status"><LoaderCircle size={18}/>Loading document readiness…</div> : error && !candidates.length ? <EmptyState Icon={AlertTriangle} title="Could not load research readiness" text={error} action={<button className="ws-button ws-button-ghost" type="button" onClick={loadWorkspace}>Retry loading</button>}/> : !eligible.length ? <EmptyState Icon={BookOpenText} title="No eligible research papers" text="Upload papers, complete NLP analysis, and create a current semantic index before extracting cross-paper knowledge."/> : <>
        <div className="knowledge-picker-toolbar"><div className="knowledge-picker-counts"><b>{selectedIds.length} selected</b><span>{eligible.length} eligible papers</span></div><label className="knowledge-paper-search"><Search size={14}/><input aria-label="Filter research papers" placeholder="Filter by title, author, or category" value={paperSearch} onChange={event => setPaperSearch(event.target.value)}/></label><button className="knowledge-button" type="button" onClick={() => setSelectedIds(allSelected ? [] : eligible.map(item => item.document_id))}>{allSelected ? 'Clear selection' : 'Select all eligible'}</button></div>
        <div className="knowledge-paper-picker">{visiblePapers.map(item => <label key={item.document_id} className={`knowledge-paper-option ${!item.eligible ? 'ineligible' : ''} ${selectedIds.includes(item.document_id) ? 'selected' : ''}`}>
          <input type="checkbox" disabled={!item.eligible} checked={selectedIds.includes(item.document_id)} onChange={() => toggleDocument(item.document_id)}/>
          <span className="knowledge-paper-check"><Check size={12}/></span>
          <span className="knowledge-paper-copy"><b>{item.title}</b><small>{item.category || 'Category unavailable'} · {item.page_count} pages · {item.authors || 'author metadata unavailable'}</small>{!item.eligible && <small className="knowledge-ineligible-note">Not selectable: {item.reason}</small>}</span>
        </label>)}</div>
        <div className="knowledge-run-controls">
          <label>Minimum papers per concept<input type="number" min="1" max={Math.max(1, selectedIds.length)} value={minDf} onChange={event => setMinDf(Number(event.target.value))}/></label>
          <label>Maximum concepts<input type="number" min="10" max="200" value={maxConcepts} onChange={event => setMaxConcepts(Number(event.target.value))}/></label>
          <label className="knowledge-llm-toggle"><input type="checkbox" checked={includeLlm} onChange={event => setIncludeLlm(event.target.checked)}/><span>Optional local Qwen findings</span><small>One bounded qwen2.5:3b call; deterministic extraction works without Ollama.</small></label>
          <button className="ws-button ws-button-primary" type="button" disabled={selectedIds.length === 0 || starting || ['queued', 'processing'].includes(run?.status)} onClick={startExtraction}><Play size={14}/>{starting ? 'Starting…' : 'Extract knowledge'}</button>
        </div>
      </>}
    </Panel>

    {run && <section className="knowledge-run-status" aria-live="polite">
      <div><span className={`knowledge-run-dot status-${run.status}`}/><b>Extraction {run.status?.replaceAll('_', ' ')}</b><small>{run.papers_analyzed || run.document_ids?.length || 0} papers · started {run.created_at ? new Date(run.created_at).toLocaleString() : 'now'}</small></div>
      {['queued', 'processing'].includes(run.status) && <span className="knowledge-running-note"><LoaderCircle size={14}/>{run.status === 'queued' ? 'Queued for the single local worker.' : `Local extraction in progress · elapsed ${Math.max(0, Math.floor((clockNow - new Date(run.started_at || run.created_at).getTime()) / 1000))} s · stage-level progress is unavailable.`}</span>}
      {run.is_stale && <p className="knowledge-stale-note"><AlertTriangle size={14}/>Source text, NLP, or semantic index changed since this run. Start a new extraction for current results.</p>}
      {run.error_message && <p className="knowledge-error">{run.error_message}</p>}
    </section>}

    {result && <>
      <div className="knowledge-stats-grid">
        {[["Papers analyzed", result.papers_analyzed, BookOpenText], ["Concepts", result.concept_count, Sparkles], ["Shared concepts", result.shared_concept_count, GitBranch], ["Corpus-unique", result.unique_concept_count, ArrowDownWideNarrow], ["Entities", result.entity_count, Users], ["Relationships", result.graph?.edge_count || 0, Network]].map(([label, value, Icon]) => <article key={label}><span><Icon size={16}/>{label}</span><b>{value}</b></article>)}
      </div>
      <p className="knowledge-duration">Deterministic extraction took {(result.duration_ms / 1000).toFixed(2)} s · saved embeddings reused · {result.graph?.nodes_truncated ? 'graph node cap applied' : `${result.graph?.node_count || 0} graph nodes`}</p>

      <div className="knowledge-main-grid">
        <Panel title="Concept explorer" subtitle={`${visibleConcepts.length} shown · score is run-relative, not scientific importance`} className="knowledge-concept-panel">
          <div className="knowledge-table-controls"><label><Search size={14}/><input placeholder="Search concepts or aliases" value={search} onChange={event => setSearch(event.target.value)}/></label><select aria-label="Filter concepts" value={conceptScope} onChange={event => setConceptScope(event.target.value)}><option value="all">All concepts</option><option value="shared">Shared concepts</option><option value="unique">Unique in selection</option></select><select aria-label="Sort concepts" value={sortBy} onChange={event => setSortBy(event.target.value)}><option value="relevance">Relevance</option><option value="frequency">Occurrences</option><option value="papers">Paper count</option></select></div>
          <div className="knowledge-concept-table"><div className="knowledge-table-heading"><span>Concept</span><span>Papers</span><span>Occurrences</span><span>Score</span></div>
            {visibleConcepts.length ? visibleConcepts.map(item => <div className="knowledge-concept-row-wrap" key={item.id}>
              <button className="knowledge-concept-row" type="button" onClick={() => setExpandedConcept(expandedConcept === item.id ? null : item.id)}><span><b>{item.normalized_name}</b><small><i>{item.concept_type === 'technical_concept' ? 'NLP v2 technical concept' : item.concept_type === 'author_keyword' ? 'NLP v2 author keyword' : 'Keyword or phrase'}</i>{item.surface_forms.join(' · ')}</small></span><span>{item.document_frequency}/{result.papers_analyzed}</span><span>{item.total_occurrences.toLocaleString()}</span><span>{item.relevance_score.toFixed(3)}</span>{expandedConcept === item.id ? <ChevronUp size={14}/> : <ChevronDown size={14}/>}</button>
              {expandedConcept === item.id && <div className="knowledge-concept-detail"><div><b>Source types</b><span>{item.source_types.join(', ')}</span></div><div><b>Associated papers</b><span>{item.document_ids.map(id => result.documents.find(doc => doc.document_id === id)?.title || id).join(' · ')}</span></div><div><b>Relevance calculation</b><span>{item.score_method}</span></div><EvidenceList ids={item.evidence_ids} evidenceById={evidenceById}/></div>}
            </div>) : <EmptyState Icon={Search} title="No matching concepts" text="Adjust the search or selected-papers filter."/>}
          </div>
          <p className="knowledge-table-foot">Occurrence counts use normalized token n-grams found in extracted text. Case, Unicode, hyphenation and conservative plural variants are merged; observed spellings are retained as aliases. Ambiguous acronyms are not expanded.</p>
        </Panel>

        <div className="knowledge-side-stack">
          <Panel title="Shared knowledge" subtitle="Repeated in distinct papers in this selection">
            {result.shared_concepts?.length ? <div className="knowledge-shared-list">{result.shared_concepts.slice(0, 14).map(item => <button type="button" key={item.id} onClick={() => { setConceptScope('shared'); setSearch(item.normalized_name); setExpandedConcept(item.id) }}><b>{item.normalized_name}</b><span>{item.document_frequency} papers</span></button>)}</div> : <EmptyState Icon={GitBranch} title="No shared concepts at this threshold" text="Lower the minimum document frequency or select more papers."/>}
            {!!result.cross_category_overlap?.length && <div className="knowledge-category-overlap"><b>Overlap across stored categories</b><p>{result.cross_category_overlap.slice(0, 5).map(item => item.concept).join(' · ')}</p><small>Category labels reflect document records, not independently verified scholarly domains.</small></div>}
          </Panel>
          <Panel title="Methodology-oriented mentions" subtitle="Section/cue matches are mentions, not proof that authors used a method">
            {result.methodology_mentions?.length ? <div className="knowledge-mention-list">{result.methodology_mentions.slice(0, 12).map((item, index) => <article key={`${item.concept_id}:${item.document_id}:${index}`}><b>{item.concept}</b><span>{item.classification.replaceAll('_', ' ')}{item.section_names?.length ? ` · stored section: ${item.section_names.join(', ')}` : ''} · {result.documents.find(doc => doc.document_id === item.document_id)?.title}</span><EvidenceList ids={item.evidence_ids} evidenceById={evidenceById}/></article>)}</div> : <p className="knowledge-muted">No concepts matched a stored section, excerpt heading, or author-action cue in the retrieved evidence.</p>}
          </Panel>
        </div>
      </div>

      <Panel title="Entity explorer" subtitle={`${result.entities_returned} returned of ${result.entity_count} normalized entities · general-purpose spaCy labels may be wrong`}>
        <div className="knowledge-table-controls"><label><Search size={14}/><input placeholder="Search entities or labels" value={entitySearch} onChange={event => setEntitySearch(event.target.value)}/></label></div>
        {result.entities_truncated && <p className="knowledge-muted">Entity list is capped for response size; counts still reflect all distinct extracted entity/label pairs.</p>}
        <div className="knowledge-entity-grid">{visibleEntities.slice(0, 120).map((item, index) => <details key={`${item.normalized_name}:${item.label}:${index}`}><summary><span><b>{item.name}</b><small>{item.surface_forms.join(' · ')}</small></span><i>{item.label}</i></summary><p>{item.document_frequency} papers · {item.total_occurrences} saved NLP mentions</p><div>{item.document_ids.map(id => result.documents.find(doc => doc.document_id === id)?.title || id).join(' · ')}</div><EvidenceList ids={item.evidence_ids} evidenceById={evidenceById}/></details>)}</div>
      </Panel>

      <Panel title="Evidence-supported knowledge graph" subtitle="Sentence co-occurrence and paper mentions only; edges do not establish causation">
        <KnowledgeGraph graph={graph || result.graph} concepts={concepts} documents={result.documents || []} evidenceById={evidenceById}/>
      </Panel>

      <div className="knowledge-findings-grid">
        <Panel title="Rule-matched finding passages" subtitle="Exact sentences selected by result-language cues; review before treating as a paper finding">
          {result.finding_candidates?.length ? <div className="knowledge-finding-list">{result.finding_candidates.map((item, index) => <article key={`${item.document_id}:${index}`}><b>{item.document_title}</b><p>{item.text}</p><EvidenceList ids={item.evidence_ids} evidenceById={evidenceById}/></article>)}</div> : <EmptyState Icon={BookOpenText} title="No finding-cue passages found" text="No saved passage matched the configured result-language rules."/>}
        </Panel>
        <Panel title="Optional Qwen findings enrichment" subtitle="At most one bounded qwen2.5:3b call; deterministic extraction remains available without it">
          <div className={`knowledge-llm-status status-${result.llm_findings?.status || 'unknown'}`}><span>{result.llm_findings?.status || 'not available'}</span>{result.llm_findings?.generation_time_ms != null && <small>{(result.llm_findings.generation_time_ms / 1000).toFixed(2)} s inference</small>}</div>
          {result.llm_findings?.message && <p className="knowledge-muted">{result.llm_findings.message}</p>}
          {result.llm_findings?.findings?.map((item, index) => <article className="knowledge-llm-finding" key={index}><b>{item.scope.replaceAll('_', ' ')}</b><p>{item.statement}</p><EvidenceList ids={item.evidence_ids} evidenceById={evidenceById}/><small>{item.review_note}</small></article>)}
        </Panel>
      </div>
      <p className="knowledge-novelty-note">“Unique” means one paper in this selected corpus only; it is not a claim of global novelty. Extracted concepts, entity labels, methodology mentions, and finding candidates are computational outputs that require source review.</p>
    </>}

    <Panel title="Saved extraction runs" subtitle="Historical runs remain visible; stale input fingerprints are labeled">
      {loading ? <p className="knowledge-muted" role="status">Loading saved knowledge runs…</p> : error ? <p className="knowledge-muted" role="alert">Saved knowledge runs could not be loaded. Retry loading to check again.</p> : history.length ? <div className="knowledge-run-history">{history.map(item => <article key={item.run_id} className={run?.run_id === item.run_id ? 'active' : ''}><div className="knowledge-history-status"><StatusBadge status={item.status}/>{item.is_stale && <span className="knowledge-history-stale">Stale source</span>}</div><span><b>{item.papers_analyzed ?? item.document_ids?.length ?? 0}</b><small>papers</small></span><span><b>{item.summary?.concept_count ?? '—'}</b><small>concepts</small></span><time dateTime={item.created_at || undefined}>{item.created_at ? new Date(item.created_at).toLocaleString() : 'Time unavailable'}</time><button className="knowledge-button" type="button" onClick={() => openRun(item.run_id)}>Open result</button></article>)}</div> : <p className="knowledge-muted">No saved knowledge runs yet.</p>}
    </Panel>
  </div>
}
