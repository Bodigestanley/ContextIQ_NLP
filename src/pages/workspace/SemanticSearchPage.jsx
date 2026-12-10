import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { AlertCircle, ArrowRight, BookOpen, ChevronDown, ChevronUp, Database, FileSearch, LoaderCircle, RefreshCw, Search, Sparkles, X } from 'lucide-react'
import { semanticApi, apiErrorMessage } from '../../services/documentsApi.js'
import { EmptyState, PageIntro, Panel } from '../../components/workspace/WorkspaceUI.jsx'
import { useWorkspacePreference } from '../../services/workspacePreferences.js'

const PAGE_SIZE = 100

function indexLabel(status) {
  return ({ not_indexed: 'Not indexed', pending: 'Index pending', indexing: 'Indexing', indexed: 'Indexed', failed: 'Index failed' })[status] || status
}

function formatPages(start, end) {
  if (!start) return 'Page unavailable'
  if (!end || start === end) return `Page ${start}`
  return `Pages ${start}–${end}`
}

export default function SemanticSearchPage() {
  const [query, setQuery] = useWorkspacePreference('search.query', '')
  const [topK, setTopK] = useWorkspacePreference('search.topK', 5)
  const [minimumSimilarity, setMinimumSimilarity] = useWorkspacePreference('search.minimumSimilarity', 0.25)
  const [documentIds, setDocumentIds] = useWorkspacePreference('search.documentIds', [])
  const [result, setResult] = useWorkspacePreference('search.result', null)
  const [searching, setSearching] = useState(false)
  const [searchError, setSearchError] = useState('')
  const [searchErrorKind, setSearchErrorKind] = useState('')
  const [indexes, setIndexes] = useState([])
  const [totalDocuments, setTotalDocuments] = useState(0)
  const [offset, setOffset] = useWorkspacePreference('search.offset', 0)
  const [indexLoading, setIndexLoading] = useState(true)
  const [indexError, setIndexError] = useState('')
  const [modelStatus, setModelStatus] = useState(null)
  const [busyId, setBusyId] = useState('')
  const [indexNotice, setIndexNotice] = useState('')

  const loadIndexList = useCallback(async () => {
    try {
      const [page, model] = await Promise.all([semanticApi.listIndexes({ offset, limit: PAGE_SIZE }), semanticApi.modelStatus()])
      setIndexes(page.items)
      setTotalDocuments(page.total)
      setModelStatus(model)
      setIndexError('')
      setIndexLoading(false)
    } catch (error) {
      setIndexError(apiErrorMessage(error))
      setIndexLoading(false)
    }
  }, [offset])

  useEffect(() => { loadIndexList() }, [loadIndexList])
  const hasActiveJobs = indexes.some(item => item.status === 'pending' || item.status === 'indexing')
  useEffect(() => {
    if (!hasActiveJobs) return undefined
    let timer
    const poll = () => {
      window.clearTimeout(timer)
      if (document.visibilityState === 'visible') loadIndexList()
      timer = window.setTimeout(poll, document.visibilityState === 'visible' ? 5000 : 15000)
    }
    timer = window.setTimeout(poll, 5000)
    document.addEventListener('visibilitychange', poll)
    return () => { window.clearTimeout(timer); document.removeEventListener('visibilitychange', poll) }
  }, [hasActiveJobs, loadIndexList])

  const selectableDocuments = useMemo(() => indexes.filter(item => item.has_extracted_text), [indexes])
  const indexedCount = indexes.filter(item => item.status === 'indexed' && item.is_current).length

  async function runSearch(event) {
    event?.preventDefault()
    if (!query.trim() || searching) return
    setSearching(true)
    setSearchError('')
    setSearchErrorKind('')
    setResult(null)
    try {
      const response = await semanticApi.search({
        query: query.trim(),
        top_k: Number(topK),
        document_ids: documentIds.length ? documentIds : null,
        minimum_similarity: Number(minimumSimilarity),
      })
      setResult(response)
    } catch (error) {
      const status = error?.response?.status
      setSearchError(apiErrorMessage(error))
      setSearchErrorKind(status === 503 ? 'model' : error?.request ? 'backend' : 'search')
    } finally {
      setSearching(false)
    }
  }

  async function runIndex(documentId, reindex = false) {
    if (busyId) return
    setBusyId(documentId)
    setIndexNotice('')
    setIndexError('')
    try {
      if (reindex) await semanticApi.reindex(documentId)
      else await semanticApi.index(documentId)
      setIndexNotice(reindex ? 'Re-indexing was queued.' : 'Indexing was queued. The PDF upload and extraction remain complete independently.')
      await loadIndexList()
    } catch (error) {
      setIndexError(apiErrorMessage(error))
      await loadIndexList()
    } finally {
      setBusyId('')
    }
  }

  function clearSearch() {
    setQuery('')
    setResult(null)
    setSearchError('')
    setSearchErrorKind('')
  }

  return <div className="semantic-page">
    <PageIntro eyebrow="LOCAL EMBEDDING RETRIEVAL" title="Semantic Search" description="Find passages across extracted research papers by meaning. Results are sourced from indexed document text."/>
    <div className="semantic-model-banner" role="status"><Database size={16}/><span><b>CPU-only · local processing</b><small>{modelStatus?.cached ? `Model cached: ${modelStatus.model}` : 'The embedding model downloads on the first indexing request; it is not downloaded on application startup.'}</small></span><span className={`semantic-model-state ${modelStatus?.cached ? 'ready' : ''}`}>{modelStatus?.cached ? 'MODEL READY' : 'MODEL NOT CACHED'}</span></div>

    <Panel title="Search your research library" subtitle="Natural-language queries retrieve source passages using cosine semantic similarity.">
      <form className="semantic-search-form" onSubmit={runSearch}>
        <label className="semantic-query-wrap"><Search size={19}/><textarea aria-label="Natural-language semantic query" value={query} onChange={event => setQuery(event.target.value)} onKeyDown={event => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); runSearch() } }} placeholder="Ask a research question, e.g. How do distributed systems recover from failures?" maxLength={1000} rows={3}/></label>
        <div className="semantic-filter-row"><label><span>Document filter</span><select aria-label="Filter semantic search documents" value={documentIds.length ? 'selected' : 'all'} onChange={event => { if (event.target.value === 'all') { setDocumentIds([]); } else { setDocumentIds(selectableDocuments.filter(item => item.status === 'indexed' && item.is_current).map(item => item.document_id)); } }}><option value="all">All indexed documents</option><option value="selected">All currently indexed (select below)</option></select></label><label><span>Top results</span><select aria-label="Number of semantic search results" value={topK} onChange={event => setTopK(Number(event.target.value))}>{[3, 5, 10, 20].map(value => <option key={value} value={value}>{value}</option>)}</select></label><label className="semantic-threshold"><span>Minimum similarity <b>{Number(minimumSimilarity).toFixed(2)}</b></span><input aria-label="Minimum semantic similarity" type="range" min="0" max="0.9" step="0.05" value={minimumSimilarity} onChange={event => setMinimumSimilarity(Number(event.target.value))}/></label><div className="semantic-search-actions"><button type="button" className="ws-button ws-button-ghost" onClick={clearSearch} disabled={!query && !result}><X size={14}/> Clear</button><button type="submit" className="ws-button ws-button-primary" disabled={!query.trim() || searching}>{searching ? <><LoaderCircle size={14} className="spin-icon"/>Searching</> : <><Search size={14}/> Search</>}</button></div></div>
        {documentIds.length > 0 && <div className="semantic-selected-docs"><span>Select documents</span>{selectableDocuments.filter(item => item.status === 'indexed' && item.is_current).map(item => <label key={item.document_id}><input type="checkbox" checked={documentIds.includes(item.document_id)} onChange={() => setDocumentIds(current => current.includes(item.document_id) ? current.filter(id => id !== item.document_id) : [...current, item.document_id])}/>{item.title}</label>)}<button type="button" onClick={() => setDocumentIds([])}>Search all indexed</button></div>}
      </form>
      <div className="semantic-score-note"><Sparkles size={13}/> Similarity scores rank vector closeness; they are not probabilities or scientific confidence values.</div>
    </Panel>

    {searchError && <div className={`semantic-error semantic-error-${searchErrorKind}`} role="alert"><AlertCircle size={16}/><span><b>{searchErrorKind === 'model' ? 'Embedding model unavailable' : searchErrorKind === 'backend' ? 'Backend unavailable' : 'Search failed'}</b><small>{searchError}</small></span></div>}
    {result && <Panel title="Search results" subtitle={`${result.result_count} passage${result.result_count === 1 ? '' : 's'} · ${result.duration_ms.toFixed(1)} ms · ${result.embedding_model}`}>
      {result.results.length === 0 ? <EmptyState Icon={FileSearch} title="No passages met the similarity threshold" text="Try a broader query, lower the minimum similarity, or index more documents."/> : <div className="semantic-results">{result.results.map(item => <article className="semantic-result-card" key={item.chunk_id}><div className="semantic-result-head"><div><b>{item.document_title}</b><small>{formatPages(item.page_start, item.page_end)} · Chunk {item.chunk_index + 1}</small></div><span className="semantic-score"><small>Semantic similarity</small><b>{item.similarity_score.toFixed(3)}</b></span></div><details><summary><span>View retrieved passage</span><ChevronDown size={14}/></summary><blockquote>{item.retrieved_text}</blockquote></details><Link className="ws-panel-link semantic-doc-link" to={`/app/documents?document=${encodeURIComponent(item.document_id)}`}>Open source document <ArrowRight size={14}/></Link><small className="semantic-chunk-id">Chunk ID: {item.chunk_id}</small></article>)}</div>}
    </Panel>}

    <Panel title="Document indexing" subtitle={`${indexedCount} of ${totalDocuments} documents currently indexed with the active embedding model. Indexing runs separately from PDF upload and text extraction.`} action={<button className="ws-button ws-button-ghost" onClick={loadIndexList} disabled={indexLoading}><RefreshCw size={14}/> Refresh</button>}>
      {modelStatus && !modelStatus.cached && <div className="semantic-inline-hint">The first index request downloads the pinned model revision once into the ignored local model cache. An unavailable download is reported as an index failure; uploaded PDFs remain intact.</div>}
      {indexNotice && <div className="ws-inline-feedback" role="status">{indexNotice}</div>}
      {indexError && <div className="semantic-error semantic-error-backend" role="alert"><AlertCircle size={15}/><span><b>Indexing service error</b><small>{indexError}</small></span><button className="ws-icon-button" onClick={() => setIndexError('')} aria-label="Dismiss indexing error"><X size={14}/></button></div>}
      {indexLoading ? <div className="docs-loading"><LoaderCircle size={17}/>Loading document index status…</div> : indexes.length === 0 ? <EmptyState Icon={BookOpen} title="No uploaded papers" text="Upload a PDF with selectable text before creating a semantic index."/> : <div className="semantic-index-list">{indexes.map(item => <article className="semantic-index-row" key={item.document_id}><div className="semantic-index-document"><BookOpen size={16}/><span><b>{item.title}</b><small>{item.original_filename}</small></span></div><div className={`semantic-index-badge index-${item.status}`}><i/>{indexLabel(item.status)}</div><small className="semantic-chunk-count">{item.chunk_count} chunks</small>{item.status === 'failed' && <small className="semantic-index-error">{item.error_message}</small>}<div className="semantic-index-actions">{item.status === 'indexing' || item.status === 'pending' ? <span className="semantic-running"><LoaderCircle size={13} className="spin-icon"/>Working</span> : item.has_extracted_text ? <><button className="ws-button ws-button-primary" disabled={busyId === item.document_id} onClick={() => runIndex(item.document_id)}>{busyId === item.document_id ? <LoaderCircle size={13} className="spin-icon"/> : <Sparkles size={13}/>} {item.status === 'indexed' ? 'Indexed' : 'Index'}</button>{item.status === 'indexed' && <button className="ws-button ws-button-ghost" disabled={busyId === item.document_id} onClick={() => runIndex(item.document_id, true)}><RefreshCw size={13}/> Reindex</button>}</> : <small className="semantic-index-unavailable">Text extraction required</small>}</div></article>)}</div>}
      {totalDocuments > PAGE_SIZE && <div className="semantic-pagination"><button className="ws-button ws-button-ghost" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}><ChevronUp size={13}/> Previous</button><span>{offset + 1}–{Math.min(offset + PAGE_SIZE, totalDocuments)} of {totalDocuments}</span><button className="ws-button ws-button-ghost" disabled={offset + PAGE_SIZE >= totalDocuments} onClick={() => setOffset(offset + PAGE_SIZE)}>Next <ChevronDown size={13}/></button></div>}
    </Panel>
  </div>
}
