import { useEffect, useMemo, useRef, useState } from 'react'
import { AlertCircle, BookOpen, Bot, Check, ChevronDown, CircleHelp, Cpu, FileText, LoaderCircle, MessageSquarePlus, Pencil, RefreshCw, Search, Send, ShieldCheck, Sparkles, Trash2, UserRound, Wifi, WifiOff, X } from 'lucide-react'
import { apiErrorMessage, assistantApi, semanticApi } from '../../services/documentsApi.js'
import { EmptyState, PageIntro } from '../../components/workspace/WorkspaceUI.jsx'
import { refreshServiceStatus, useServiceStatus } from '../../services/serviceStatus.js'
import { useWorkspacePreference } from '../../services/workspacePreferences.js'
import { beginAssistantActivity, finishAssistantActivity, getAssistantActivity, useAssistantActivity } from '../../services/assistantActivity.js'
import '../../styles/assistantChats.css'

const suggestions = [
  'What findings are reported in the indexed papers?',
  'Which methods do the source passages describe?',
  'What evidence discusses limitations or future work?',
]

function pageLabel(start, end) {
  if (start == null && end == null) return 'Page information unavailable'
  if (start === end || end == null) return `Page ${start}`
  if (start == null) return `Through page ${end}`
  return `Pages ${start}–${end}`
}

function LinkedAnswer({ text, onCitation }) {
  return text.split(/(\[C\d+\])/g).map((part, index) => {
    const match = part.match(/^\[(C\d+)\]$/)
    return match
      ? <button type="button" className="rag-inline-citation" key={`${part}-${index}`} onClick={() => onCitation(match[1])}>{part}</button>
      : <span key={index}>{part}</span>
  })
}

export default function AssistantPage() {
  const [input, setInput] = useState('')
  const [messages, setMessages] = useState([])
  const [localBusy, setLocalBusy] = useState(false)
  const assistantActivity = useAssistantActivity()
  const serviceState = useServiceStatus()
  const status = serviceState.value
  const [papers, setPapers] = useState([])
  const [papersLoaded, setPapersLoaded] = useState(false)
  const [documentIds, setDocumentIds] = useWorkspacePreference('assistant.documentIds', null, value => value === null || Array.isArray(value) ? value : null)
  const [topK, setTopK] = useWorkspacePreference('assistant.topK', 5)
  const [minimumSimilarity, setMinimumSimilarity] = useWorkspacePreference('assistant.minimumSimilarity', 0.25)
  const [conversationId, setConversationId] = useWorkspacePreference('assistant.conversationId', '')
  const busy = localBusy || assistantActivity?.conversationId === conversationId
  const [conversations, setConversations] = useState([])
  const [conversationSearch, setConversationSearch] = useState('')
  const [conversationLoading, setConversationLoading] = useState(true)
  const [conversationHasMore, setConversationHasMore] = useState(false)
  const [conversationError, setConversationError] = useState('')
  const [historyOpen, setHistoryOpen] = useState(false)
  const [saveState, setSaveState] = useState('Saved locally')
  const [loadError, setLoadError] = useState('')
  const [openCitation, setOpenCitation] = useState('')
  const [elapsedSeconds, setElapsedSeconds] = useState(0)
  const bottom = useRef(null)
  const requestStartedAt = useRef(null)
  const selectedConversationRef = useRef(conversationId)
  useEffect(() => { selectedConversationRef.current = conversationId }, [conversationId])
  const indexedPapers = useMemo(() => papers.filter(item => item.status === 'indexed' && item.is_current), [papers])

  async function refresh() {
    refreshServiceStatus()
    try { const indexResult = await semanticApi.listIndexes({ offset: 0, limit: 100 }); setPapers(indexResult.items); setPapersLoaded(true); setLoadError('') }
    catch (error) { setLoadError(apiErrorMessage(error)) }
  }

  useEffect(() => {
    refresh()
    let active = true
    assistantApi.conversations({ offset: 0, limit: 30 }).then(data => {
      if (!active) return
      setConversations(data.items || [])
      setConversationHasMore(Boolean(data.has_more))
      const preferred = data.items?.find(item => item.conversation_id === conversationId) || data.items?.[0]
      if (preferred) setConversationId(preferred.conversation_id)
      else setConversationId('')
    }).catch(error => { if (active) setConversationError(apiErrorMessage(error)) }).finally(() => { if (active) setConversationLoading(false) })
    return () => { active = false }
  }, [])
  useEffect(() => {
    if (!conversationId) { setMessages([]); return undefined }
    let active = true
    let timer
    const load = async () => {
      if (document.visibilityState !== 'visible') { timer = window.setTimeout(load, 5000); return }
      try {
        const data = await assistantApi.messages(conversationId, { offset: 0, limit: 100 }, false)
        if (!active) return
        const loaded = (data.items || []).map(item => item.role === 'assistant'
          ? item.status === 'failed' ? { role: 'error', text: item.text, question: '', failureCategory: item.response?.failure_category } : { role: 'assistant', ...(item.response || {}), answer: item.response?.answer || item.text, savedMessageId: item.message_id }
          : { role: 'user', text: item.text, status: item.status, messageId: item.message_id })
        setMessages(loaded)
        const processing = loaded.some(item => item.status === 'processing')
        setLocalBusy(processing)
        if (processing) timer = window.setTimeout(load, 3000)
      } catch (error) { if (active) setConversationError(apiErrorMessage(error)) }
    }
    load()
    return () => { active = false; window.clearTimeout(timer) }
  }, [conversationId])
  useEffect(() => {
    const timer = window.setTimeout(() => {
      assistantApi.conversations({ q: conversationSearch, offset: 0, limit: 30 }).then(data => { setConversations(data.items || []); setConversationHasMore(Boolean(data.has_more)) }).catch(error => setConversationError(apiErrorMessage(error)))
    }, conversationSearch ? 250 : 0)
    return () => window.clearTimeout(timer)
  }, [conversationSearch])
  async function loadMoreConversations() {
    try { const data = await assistantApi.conversations({ q: conversationSearch, offset: conversations.length, limit: 30 }); setConversations(previous => [...previous, ...(data.items || [])]); setConversationHasMore(Boolean(data.has_more)) }
    catch (error) { setConversationError(apiErrorMessage(error)) }
  }
  useEffect(() => {
    if (!papersLoaded || documentIds === null) return
    const available = new Set(papers.filter(item => item.status === 'indexed' && item.is_current).map(item => item.document_id))
    setDocumentIds(previous => previous.filter(id => available.has(id)))
  }, [papersLoaded, papers, documentIds === null, setDocumentIds])
  useEffect(() => { bottom.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }) }, [messages, busy])
  useEffect(() => {
    if (!busy || requestStartedAt.current == null) return undefined
    const timer = window.setInterval(() => setElapsedSeconds(Math.floor((Date.now() - requestStartedAt.current) / 1000)), 1000)
    return () => window.clearInterval(timer)
  }, [busy])

  function toggleDocument(id) {
    setDocumentIds(current => {
      if (current === null) return indexedPapers.map(item => item.document_id).filter(value => value !== id)
      return current.includes(id) ? current.filter(value => value !== id) : [...current, id]
    })
  }

  async function startNewChat() {
    try {
      const created = await assistantApi.createConversation()
      setConversationId(created.conversation_id)
      selectedConversationRef.current = created.conversation_id
      setMessages([]); setOpenCitation(''); setLocalBusy(false); setSaveState('Saved locally')
      setConversations(previous => [created, ...previous])
    } catch (error) { setConversationError(apiErrorMessage(error)) }
  }

  async function openConversation(id) {
    setConversationId(id); selectedConversationRef.current = id; setLocalBusy(false); setOpenCitation('')
  }

  async function renameConversation(item) {
    const title = window.prompt('Rename conversation', item.title)
    if (!title?.trim()) return
    try { await assistantApi.renameConversation(item.conversation_id, title.trim()); setConversations(previous => previous.map(row => row.conversation_id === item.conversation_id ? { ...row, title: title.trim() } : row)) }
    catch (error) { setConversationError(apiErrorMessage(error)) }
  }

  async function removeConversation(item) {
    if (!window.confirm(`Delete “${item.title}” and its local messages?`)) return
    try {
      await assistantApi.deleteConversation(item.conversation_id)
      setConversations(previous => previous.filter(row => row.conversation_id !== item.conversation_id))
      if (conversationId === item.conversation_id) { const next = conversations.find(row => row.conversation_id !== item.conversation_id); setConversationId(next?.conversation_id || ''); setMessages([]) }
    } catch (error) { setConversationError(apiErrorMessage(error)) }
  }

  async function send(value = input, { recordUser = true } = {}) {
    const question = value.trim()
    if (!question || busy) return
    if (getAssistantActivity()) { setConversationError('A local model request is still running in another conversation. Wait for it to finish before sending another question.'); return }
    let activeConversation = conversationId
    if (!activeConversation) {
      try { const created = await assistantApi.createConversation(); activeConversation = created.conversation_id; setConversationId(activeConversation); selectedConversationRef.current = activeConversation; setConversations(previous => [created, ...previous]) }
      catch (error) { setConversationError(apiErrorMessage(error)); return }
    }
    const clientMessageId = crypto.randomUUID()
    if (recordUser) setInput('')
    setMessages(previous => [...previous, { role: 'user', text: question, status: 'processing', messageId: clientMessageId }])
    setSaveState('Saving locally…')
    beginAssistantActivity(activeConversation, question)
    requestStartedAt.current = Date.now()
    setElapsedSeconds(0)
    setLocalBusy(true)
    try {
      const response = await assistantApi.chat({
        question,
        document_ids: documentIds,
        top_k: Number(topK),
        minimum_similarity: Number(minimumSimilarity),
        conversation_id: activeConversation,
        client_message_id: clientMessageId,
      })
      if (selectedConversationRef.current === activeConversation) setMessages(previous => [...previous.slice(0, -1), { ...previous.at(-1), status: 'completed' }, { role: 'assistant', ...response }])
      setConversations(previous => previous.map(item => item.conversation_id === activeConversation ? { ...item, message_count: (item.message_count || 0) + 2, updated_at: new Date().toISOString() } : item))
      setSaveState('Saved locally')
    } catch (error) {
      const payload = error?.response?.data || {}
      const detail = payload.detail
      if (selectedConversationRef.current === activeConversation) setMessages(previous => [...previous.slice(0, -1), { ...previous.at(-1), status: 'failed' }, {
        role: 'error', text: apiErrorMessage(error), question,
        failureCategory: payload.failure_category || detail?.code || null,
        evidence: payload.evidence_previews || [],
        effectiveScope: payload.effective_scope || null,
      }])
      setConversations(previous => previous.map(item => item.conversation_id === activeConversation ? { ...item, message_count: (item.message_count || 0) + 2, updated_at: new Date().toISOString() } : item))
      setSaveState('Saved locally')
    } finally {
      setLocalBusy(false)
      finishAssistantActivity(activeConversation)
      requestStartedAt.current = null
    }
  }

  function showCitation(id) {
    setOpenCitation(id)
    window.setTimeout(() => document.getElementById(`assistant-citation-${id}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' }), 50)
  }

  const ready = Boolean(status?.rag_available)
  const ollamaLabel = serviceState.stale ? 'Last known' : serviceState.phase === 'unreachable' ? 'Temporarily unreachable' : !status ? 'Checking' : status.ollama_available ? 'Connected' : 'Offline'
  const modelLabel = serviceState.stale ? (status?.model_available ? 'Last known installed' : 'Last known status unknown') : serviceState.phase === 'unreachable' || status?.ollama_state === 'offline' ? 'Status unknown' : !status ? 'Checking' : status.model_available ? 'Installed' : 'Missing'
  const setupConfirmed = Boolean(status && !serviceState.stale && serviceState.phase !== 'unreachable' && (!status.ollama_available || !status.model_available))
  const selectedCount = documentIds === null ? indexedPapers.length : documentIds.length

  return <div className="assistant-page rag-page">
    <PageIntro eyebrow="LOCAL RESEARCH CONVERSATION" title="AI Research Assistant" description="Ask questions grounded in retrieved passages from your indexed PDFs. Saved conversations stay in the local SQLite database; previous answers are opened without another model request." actions={<button className="ws-button ws-button-ghost" onClick={refresh}><RefreshCw size={14}/> Refresh status</button>}/>

    <div className={`rag-service-banner ${ready ? 'ready' : ''}`} role="status">
      {status?.ollama_available ? <Wifi size={17}/> : serviceState.phase === 'unreachable' ? <Wifi size={17}/> : <WifiOff size={17}/>}
      <div className="rag-service-main"><b>{serviceState.stale ? 'Showing last known local service status' : serviceState.phase === 'unreachable' ? 'Status temporarily unavailable' : ready ? 'Local RAG ready' : status ? 'Local RAG unavailable' : 'Checking local services'}</b><span>{serviceState.error || status?.message || loadError || 'Checking the local Ollama service and document index…'}</span></div>
      <div className="rag-service-badges"><span className={status?.ollama_available ? 'on' : ''}>Ollama {ollamaLabel}</span><span className={status?.model_available ? 'on' : ''}>{status?.configured_model || 'qwen2.5:3b'} {modelLabel}</span><span className={status?.semantic_retrieval_available ? 'on' : ''}>Retrieval {serviceState.stale ? 'Last known' : serviceState.phase === 'unreachable' ? 'Status unknown' : !status ? 'Checking' : status.semantic_retrieval_available ? 'Ready' : 'Unavailable'}</span></div>
    </div>
    {setupConfirmed && !status.ollama_available && <div className="rag-setup-note"><CircleHelp size={15}/><div><b>Set up local Ollama</b><code>ollama --version</code><code>ollama pull qwen2.5:3b</code><code>ollama list</code><small>These are manual setup commands. ContextIQ never downloads an LLM model automatically.</small></div></div>}
    {loadError && <div className="semantic-error semantic-error-backend" role="alert"><AlertCircle size={15}/><span><b>Backend unavailable</b><small>{loadError}</small></span></div>}

    <section className={`rag-conversation-history ${historyOpen ? 'history-open' : ''}`} aria-label="Recent conversations">
      <div className="rag-history-heading"><button type="button" className="rag-history-mobile-toggle" onClick={() => setHistoryOpen(open => !open)}><MessageSquarePlus size={15}/>Recent chats <span>{conversations.length}</span></button><button type="button" className="ws-button ws-button-ghost rag-new-chat" onClick={startNewChat}><MessageSquarePlus size={14}/> New chat</button><label className="rag-chat-search"><Search size={14}/><input aria-label="Search chats" placeholder="Search chats" value={conversationSearch} onChange={event => setConversationSearch(event.target.value)}/></label><small className="rag-save-indicator"><Check size={12}/>{saveState}</small></div>
      {conversationError && <p className="rag-history-error" role="alert">{conversationError}</p>}
      <div className="rag-history-list">{conversationLoading ? <p role="status">Loading local conversations…</p> : !conversations.length ? <p>No saved conversations yet. Start a new chat to create one.</p> : <>{[['Today', conversations.filter(item => new Date(item.updated_at).toDateString() === new Date().toDateString())], ['Older', conversations.filter(item => new Date(item.updated_at).toDateString() !== new Date().toDateString())]].map(([label, items]) => items.length > 0 && <section key={label}><b>{label}</b><div>{items.map(item => <article key={item.conversation_id} className={`rag-history-item ${item.conversation_id === conversationId ? 'active' : ''}`}><button type="button" className="rag-history-open" onClick={() => openConversation(item.conversation_id)}><b>{item.title}</b><small>{item.message_count} messages · {new Date(item.updated_at).toLocaleString()}</small></button><button type="button" aria-label={`Rename ${item.title}`} title="Rename" onClick={() => renameConversation(item)}><Pencil size={13}/></button><button type="button" aria-label={`Delete ${item.title}`} title="Delete" onClick={() => removeConversation(item)}><Trash2 size={13}/></button></article>)}</div></section>)}{conversationHasMore&&<button type="button" className="rag-history-load-more" onClick={loadMoreConversations}>Load more chats</button>}</>}</div>
    </section>
    <div className="assistant-workspace rag-workspace">
      <section className="chat-panel rag-chat-panel">
        <div className="chat-topline"><span className="chat-state-icon"><Bot size={17}/></span><span><b>Research assistant</b><small>{status?.configured_model || 'qwen2.5:3b'} · CPU · each question is processed independently</small></span><span className={`chat-backend-badge ${ready ? 'rag-live-badge' : ''}`}><i/>{serviceState.stale ? 'LAST KNOWN' : serviceState.phase === 'unreachable' ? 'STATUS UNKNOWN' : ready ? 'LOCAL RAG' : status ? 'UNAVAILABLE' : 'CHECKING'}</span></div>
        <div className="chat-scroll rag-chat-scroll" aria-live="polite">
          {messages.length === 0 ? <div className="chat-welcome"><div className="assistant-orb"><Sparkles size={21}/></div><h3>Ask about evidence in your papers.</h3><p>Answers are generated only from the retrieved passages shown below each response. If no passage meets the threshold, the assistant will not call the language model.</p><div className="suggestion-list">{suggestions.map(suggestion => <button key={suggestion} onClick={() => send(suggestion)} disabled={busy}>{suggestion}<span>↗</span></button>)}</div></div> : messages.map((message, index) => <div className={`chat-message ${message.role === 'assistant' ? 'assistant' : message.role}`} key={`${message.role}-${index}`}>
            <span className="message-avatar">{message.role === 'user' ? <UserRound size={15}/> : message.role === 'error' ? <AlertCircle size={15}/> : <Bot size={15}/>}</span>
            <div className="message-body">
              <span className="message-author">{message.role === 'user' ? 'You' : message.role === 'error' ? 'Request failed' : `ContextIQ · ${message.model_name}`}</span>
              {message.role === 'assistant' ? <>
                <div className={`rag-answer-type ${message.answer_type || 'generated'}`}>
                  {message.answer_type === 'extractive' ? 'Extracted document information' : message.answer_type === 'evidence_fallback' ? 'Paper-by-paper evidence · not a synthesized comparison' : message.answer_type === 'validation_failure' ? 'Model response not accepted' : message.answer_type === 'insufficient_evidence' || message.insufficient_evidence ? 'Insufficient evidence' : 'AI-generated response'}
                </div>
                {message.effective_scope && <div className="rag-effective-scope"><b>Effective scope</b><span>{message.effective_scope.mode?.replaceAll('_', ' ')} · {message.effective_scope.document_titles?.join(' · ') || 'No indexed papers selected'}</span></div>}
                <p className={message.insufficient_evidence ? 'rag-insufficient-answer' : ''}>{message.answer.split('\n\n').map((line, lineIndex) => <span className="rag-answer-line" key={lineIndex}><LinkedAnswer text={line} onCitation={showCitation}/></span>)}</p>
                <div className="rag-answer-meta"><span><FileText size={12}/>{message.answer_type === 'generated' ? 'Citation IDs and page links resolve; inspect passages to assess claim support.' : message.answer_type === 'extractive' ? 'Source wording extracted from the cited passage; only layout whitespace is normalized.' : message.answer_type === 'evidence_fallback' ? 'Independent source extracts are listed by paper; no cross-paper relationship is inferred.' : message.evidence_previews?.length ? 'Retrieved excerpts are separate from any accepted generated answer.' : 'No generated answer was accepted.'}</span><small>{message.retrieved_passage_count} passage{message.retrieved_passage_count === 1 ? '' : 's'} · retrieval {message.retrieval_time_ms.toFixed(0)} ms · context {Number(message.context_construction_time_ms || 0).toFixed(0)} ms · generation {message.generation_time_ms.toFixed(0)} ms · validation {Number(message.validation_time_ms || 0).toFixed(0)} ms · total {Number(message.total_time_ms || 0).toFixed(0)} ms</small></div>
                {message.failure_category && <p className="rag-failure-category">Validation category: {message.failure_category.replaceAll('_', ' ')}</p>}
                {message.citations?.length > 0 && <div className="rag-citations"><b>Retrieved source passages</b>{message.citations.map(citation => <details className="rag-citation" id={`assistant-citation-${citation.citation_id}`} key={citation.citation_id} open={openCitation === citation.citation_id} onToggle={event => { if (!event.currentTarget.open && openCitation === citation.citation_id) setOpenCitation('') }}><summary><span className="rag-citation-id">{citation.citation_id}</span><span className="rag-citation-title"><b>{citation.document_title}</b><small>{pageLabel(citation.page_start, citation.page_end)} · Chunk {citation.chunk_id}</small></span><ChevronDown size={14}/></summary><blockquote>{citation.supporting_passage}</blockquote></details>)}</div>}
                {message.evidence_previews?.length > 0 && <div className="rag-citations rag-evidence-previews"><b>Retrieved evidence excerpts <small>Extractive preview only; this is not a generated answer.</small></b>{message.evidence_previews.map(evidence => <details className="rag-citation" id={`assistant-citation-${evidence.citation_id}`} key={evidence.citation_id} open={openCitation === evidence.citation_id} onToggle={event => { if (!event.currentTarget.open && openCitation === evidence.citation_id) setOpenCitation('') }}><summary><span className="rag-citation-id">{evidence.citation_id}</span><span className="rag-citation-title"><b>{evidence.document_title}</b><small>{pageLabel(evidence.page_start, evidence.page_end)} · Chunk {evidence.chunk_id}</small></span><ChevronDown size={14}/></summary><blockquote>{evidence.supporting_passage}</blockquote></details>)}</div>}
              </> : message.role === 'error' ? <>
                <p>{message.text}</p>
                {message.failureCategory && <small className="rag-failure-category">Failure category: {message.failureCategory.replaceAll('_', ' ')}</small>}
                {message.effectiveScope?.document_titles?.length > 0 && <div className="rag-effective-scope"><b>Effective scope</b><span>{message.effectiveScope.document_titles.join(' · ')}</span></div>}
                {message.evidence?.length > 0 && <div className="rag-citations rag-evidence-previews"><b>Retrieved evidence excerpts <small>These excerpts are source text, not a generated answer.</small></b>{message.evidence.map(evidence => <details className="rag-citation" key={evidence.citation_id}><summary><span className="rag-citation-id">{evidence.citation_id}</span><span className="rag-citation-title"><b>{evidence.document_title}</b><small>{pageLabel(evidence.page_start, evidence.page_end)} · Chunk {evidence.chunk_id}</small></span><ChevronDown size={14}/></summary><blockquote>{evidence.supporting_passage}</blockquote></details>)}</div>}
                <button className="ws-button ws-button-ghost rag-retry" type="button" disabled={busy} onClick={() => send(message.question, { recordUser: false })}><RefreshCw size={13}/> Retry question</button>
              </> : <p>{message.text}</p>}
            </div>
          </div>)}
          {busy && <div className="chat-message assistant" role="status"><span className="message-avatar"><Bot size={15}/></span><div className="message-body"><span className="message-author">Request in progress</span><div className="rag-waiting"><LoaderCircle size={15} className="spin-icon"/>Working locally · {elapsedSeconds}s elapsed. Retrieval and model generation are synchronous; completed phase timings appear with the response.</div></div></div>}
          <div ref={bottom}/>
        </div>
        <form className="chat-compose rag-chat-compose" onSubmit={event => { event.preventDefault(); send() }}><textarea aria-label="Ask the local research assistant" placeholder="Ask a question about indexed papers…" value={input} onChange={event => setInput(event.target.value)} onKeyDown={event => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); send() } }} rows={2}/><div className="compose-actions"><span><ShieldCheck size={13}/> Retrieved-source answers · no cloud API</span><button aria-label="Send question" disabled={!input.trim() || busy}><Send size={16}/></button></div></form>
      </section>

      <aside className="context-panel rag-context-panel">
        <div className="context-head"><span><BookOpen size={16}/></span><div><b>Research library</b><small>Only current semantic indexes can be searched</small></div><button aria-label="Refresh paper index status" title="Refresh index status" onClick={refresh}><RefreshCw size={14}/></button></div>
        <div className="context-count">{selectedCount} SELECTED <span>INDEXED PAPERS</span></div>
        <div className="rag-filter-row"><label><span>Passages</span><select aria-label="Number of retrieved passages" value={topK} onChange={event => setTopK(Number(event.target.value))}>{[3, 5, 8, 10, 15, 20].map(value => <option key={value} value={value}>{value}</option>)}</select></label><label><span>Minimum similarity {Number(minimumSimilarity).toFixed(2)}</span><input aria-label="Minimum passage similarity" type="range" min="0" max="0.9" step="0.05" value={minimumSimilarity} onChange={event => setMinimumSimilarity(Number(event.target.value))}/></label></div>
        <label className="rag-select-all"><input type="checkbox" checked={documentIds === null} onChange={event => setDocumentIds(event.target.checked ? null : indexedPapers.map(item => item.document_id))}/><span className="context-check"><Check size={11}/></span> Search all indexed papers</label>
        {papers.length === 0 ? <EmptyState Icon={FileText} title="No papers loaded" text="The backend document index is unavailable or empty."/> : <div className="context-doc-list rag-doc-list">{papers.map(paper => {
          const indexed = paper.status === 'indexed' && paper.is_current
          const checked = indexed && (documentIds === null || documentIds.includes(paper.document_id))
          return <label className={`context-doc ${!indexed ? 'rag-paper-unavailable' : ''}`} key={paper.document_id} title={!indexed ? 'Index this document from Semantic Search first' : paper.title}><input type="checkbox" checked={checked} disabled={!indexed} onChange={() => toggleDocument(paper.document_id)}/><span className="context-check"><Check size={11}/></span><span className="context-doc-icon"><FileText size={14}/></span><span><b>{paper.title}</b><small>{indexed ? `${paper.chunk_count} passages indexed` : paper.status === 'failed' ? 'Index failed' : paper.has_extracted_text ? 'Not indexed' : 'Text extraction required'}</small></span></label>
        })}</div>}
        {indexedPapers.length === 0 && <div className="rag-no-index"><AlertCircle size={14}/> Index a PDF from Semantic Search before asking about it.</div>}
        <div className="context-divider"/>
        <div className="rag-capability-list"><div><Cpu size={14}/><span>Ollama</span><b>{ollamaLabel}</b></div><div><Sparkles size={14}/><span>Model</span><b>{modelLabel}</b></div><div><BookOpen size={14}/><span>Retrieval</span><b>{serviceState.stale ? 'Last known' : serviceState.phase === 'unreachable' ? 'Status unknown' : status ? status.semantic_retrieval_available ? 'Ready' : 'Unavailable' : 'Checking'}</b></div><div><ShieldCheck size={14}/><span>Citations</span><b>Source links checked</b></div></div>
        <div className="rag-grounding-note"><ShieldCheck size={15}/><span>Source IDs and passage links are validated. This does not prove the model’s wording is entailed by its citations; review each passage.</span></div>
      </aside>
    </div>
    <div className="rag-clear-row"><span><FileText size={13}/> Conversations, answers, scopes and citation excerpts are saved locally in SQLite.</span><small>{conversationId ? `Conversation ${conversationId.slice(0, 8)}…` : 'No conversation selected'}</small></div>
  </div>
}
