import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { Activity, ArrowRight, BookOpen, Braces, Check, CircleAlert, FileText, Filter, FlaskConical, Layers3, LoaderCircle, Play, RefreshCw, ScanSearch, Sparkles, TextSearch } from 'lucide-react'
import { documentsApi, nlpApi, apiErrorMessage } from '../../services/documentsApi.js'
import { NlpKeywordChart } from '../../components/charts/WorkspaceCharts.jsx'
import { EmptyState, PageIntro, Panel, StatCard, StatusBadge } from '../../components/workspace/WorkspaceUI.jsx'
import { useWorkspacePreference } from '../../services/workspacePreferences.js'

const PIPELINE = [
  ['Text normalization', 'Normalize Unicode, controls, and whitespace', TextSearch],
  ['Sentence and word tokens', 'NLTK tokenization with a safe fallback', Activity],
  ['Stop-word filtering', 'NLTK English list; keeps negation and acronyms', Filter],
  ['Stemming and lemmas', 'Porter stemming and spaCy lemmatization', Layers3],
  ['Keyword frequency', 'Ranked frequency and relative frequency', FlaskConical],
  ['Named entities', 'spaCy labels with occurrence counts and context', ScanSearch],
  ['TF-IDF', 'Document scores or corpus-relative comparison', Braces],
]

function ErrorNotice({ message, onRetry }) {
  return <div className="ws-backend-error nlp-error" role="alert"><span><CircleAlert size={17}/></span><div><b>NLP data could not be loaded.</b><p>{message}</p></div><button className="ws-button ws-button-ghost" onClick={onRetry}><RefreshCw size={14}/> Retry</button></div>
}

function SampleList({ items, empty = 'No samples available.' }) {
  return items?.length ? <div className="nlp-sample-list">{items.map((item, index) => <span key={`${item}-${index}`}>{item}</span>)}</div> : <p className="nlp-muted">{empty}</p>
}

function stepState(title, analysis) {
  if (title === 'Named entities' && !analysis.capabilities.named_entity_recognition) return 'UNAVAILABLE'
  if (title === 'Stemming and lemmas' && !analysis.capabilities.lemmatization) return 'PARTIAL'
  if (title === 'Sentence and word tokens' && analysis.capabilities.sentence_tokenization === 'regex_fallback') return 'FALLBACK'
  return 'PROCESSED'
}

export default function NLPPage() {
  const [documents, setDocuments] = useState([])
  const [selectedId, setSelectedId] = useWorkspacePreference('nlp.selectedDocumentId', '')
  const [loadingDocuments, setLoadingDocuments] = useState(true)
  const [documentsError, setDocumentsError] = useState('')
  const [analysis, setAnalysis] = useState(null)
  const [analysisError, setAnalysisError] = useState('')
  const [loadingAnalysis, setLoadingAnalysis] = useState(false)
  const [running, setRunning] = useState(false)
  const [reload, setReload] = useState(0)
  const [originalPreview, setOriginalPreview] = useState('')
  const [entityFilter, setEntityFilter] = useWorkspacePreference('nlp.entityFilter', '')
  const [entitySearch, setEntitySearch] = useWorkspacePreference('nlp.entitySearch', '')
  const [entityLimit, setEntityLimit] = useWorkspacePreference('nlp.entityLimit', 24)
  const [corpusIds, setCorpusIds] = useWorkspacePreference('nlp.corpusIds', [])
  const [corpusResult, setCorpusResult] = useWorkspacePreference('nlp.corpusResult', null)
  const [corpusError, setCorpusError] = useState('')
  const [runningCorpus, setRunningCorpus] = useState(false)

  useEffect(() => {
    let active = true
    setLoadingDocuments(true)
    setDocumentsError('')
    documentsApi.list({ offset: 0, limit: 100, sort: 'newest' })
      .then(result => { if (active) setDocuments(result.items) })
      .catch(error => { if (active) setDocumentsError(apiErrorMessage(error)) })
      .finally(() => { if (active) setLoadingDocuments(false) })
    return () => { active = false }
  }, [reload])

  useEffect(() => {
    if (!documents.length) { setSelectedId(''); return }
    if (selectedId && documents.some(document => document.id === selectedId)) return
    const first = documents.find(document => document.has_extracted_text) || documents[0]
    setSelectedId(first.id)
  }, [documents, selectedId])

  useEffect(() => {
    if (!selectedId) { setAnalysis(null); setOriginalPreview(''); return }
    let active = true
    setAnalysis(null)
    setAnalysisError('')
    setLoadingAnalysis(true)
    nlpApi.analysis(selectedId)
      .then(result => { if (active) setAnalysis(result) })
      .catch(error => {
        if (!active) return
        if (error?.response?.status !== 404) setAnalysisError(apiErrorMessage(error))
      })
      .finally(() => { if (active) setLoadingAnalysis(false) })
    documentsApi.text(selectedId, { page_number: 1 })
      .then(result => { if (active) setOriginalPreview(result.pages?.[0]?.text || '') })
      .catch(() => { if (active) setOriginalPreview('') })
    setCorpusResult(null)
    return () => { active = false }
  }, [selectedId, reload])

  const selectedDocument = documents.find(document => document.id === selectedId)
  const entities = analysis?.entities || []
  const entityLabels = useMemo(() => [...new Set(entities.map(entity => entity.label))].sort(), [entities])
  const visibleEntities = useMemo(() => entities.filter(entity => (!entityFilter || entity.label === entityFilter) && (!entitySearch || entity.text.toLocaleLowerCase().includes(entitySearch.toLocaleLowerCase()))), [entities, entityFilter, entitySearch])
  const hasText = Boolean(selectedDocument?.has_extracted_text)
  const statusLabel = analysis?.status || (loadingAnalysis ? 'loading' : 'not analyzed')

  async function runAnalysis() {
    if (!selectedId || !hasText || running) return
    setRunning(true)
    setAnalysisError('')
    try { setAnalysis(await nlpApi.analyze(selectedId, { max_keywords: 30 })) }
    catch (error) { setAnalysisError(apiErrorMessage(error)) }
    finally { setRunning(false) }
  }

  async function runCorpusTfidf() {
    if (corpusIds.length < 2 || runningCorpus) return
    setRunningCorpus(true)
    setCorpusError('')
    try { setCorpusResult(await nlpApi.corpusTfidf(corpusIds)) }
    catch (error) { setCorpusError(apiErrorMessage(error)) }
    finally { setRunningCorpus(false) }
  }

  function toggleCorpusDocument(id) {
    if (corpusIds.includes(id)) setCorpusIds(current => current.filter(item => item !== id))
    else if (corpusIds.length >= 25) { setCorpusError('Select no more than 25 papers for one corpus comparison.'); return }
    else setCorpusIds(current => [...current, id])
    setCorpusError('')
    setCorpusResult(null)
  }

  return <div className="nlp-page">
    <PageIntro eyebrow="DOCUMENT INTELLIGENCE" title="Natural Language Processing" description="Run local NLP on extracted research text. Automated terms and entity labels need human review." actions={documents.length > 0 && <label className="ws-select-wrap"><span>Research paper</span><select aria-label="Select research paper for NLP analysis" value={selectedId} onChange={event => setSelectedId(event.target.value)}>{documents.map(document => <option key={document.id} value={document.id}>{document.title}</option>)}</select></label>}/>

    {documentsError && <ErrorNotice message={documentsError} onRetry={() => setReload(value => value + 1)}/>}
    {loadingDocuments ? <div className="docs-loading"><LoaderCircle size={18}/>Loading uploaded documents…</div> : documentsError ? null : documents.length === 0 ? <EmptyState Icon={FileText} title="No uploaded research papers" text="Upload a PDF with selectable text before running NLP analysis." action={<Link className="ws-button ws-button-primary" to="/app/documents">Open document library <ArrowRight size={14}/></Link>}/> : <>
      {analysisError && <ErrorNotice message={analysisError} onRetry={() => setReload(value => value + 1)}/>}
      <div className="nlp-selected-banner"><span><FileText size={15}/>{selectedDocument?.title || 'Selected paper'}</span><span>{selectedDocument?.original_filename}</span><StatusBadge status={selectedDocument?.processing_status}/></div>
      {!hasText && <div className="nlp-capability-warning" role="status"><CircleAlert size={15}/>This PDF has no selectable extracted text. Scanned-document OCR is not part of this stage.</div>}

      {loadingAnalysis ? <div className="docs-loading"><LoaderCircle size={18}/>Loading saved NLP analysis…</div> : !analysis && !analysisError ? <Panel title="Analyze this paper" subtitle="The original extracted PDF text will remain unchanged."><div className="nlp-ready-state"><span><Sparkles size={20}/></span><div><b>{hasText ? 'Ready for local CPU analysis' : 'Text extraction is unavailable'}</b><p>{hasText ? 'The pipeline computes text statistics, terms, entities, abstract cues, and document-level TF-IDF.' : 'Choose a paper with selectable text or upload another PDF.'}</p></div><button className="ws-button ws-button-primary" onClick={runAnalysis} disabled={!hasText || running}>{running ? <><LoaderCircle size={14} className="spin-icon"/>Analyzing</> : <><Play size={14}/>Run NLP analysis</>}</button></div></Panel> : null}

      {analysis && <>
        <Panel title="Text analysis pipeline" subtitle={`Saved result · ${analysis.processing_version}`} action={<div className="nlp-run-actions"><StatusBadge status={statusLabel}/><button className="ws-button ws-button-ghost" onClick={runAnalysis} disabled={!hasText || running}>{running ? <LoaderCircle size={14} className="spin-icon"/> : <RefreshCw size={14}/>}Rerun analysis</button></div>}>
          <div className="nlp-pipeline">{PIPELINE.map(([title, description, Icon], index) => {const state = stepState(title, analysis); return <div className="pipeline-step" key={title}><div className="pipeline-icon"><Icon size={16}/></div><span className="pipeline-index">0{index + 1}</span><b>{title}</b><small>{description}</small><span className={`nlp-step-state ${state === 'UNAVAILABLE' ? 'is-unavailable' : state === 'PARTIAL' || state === 'FALLBACK' ? 'is-partial' : 'is-ready'}`}>{state}</span>{index < PIPELINE.length - 1 && <ArrowRight className="pipeline-arrow" size={14}/>}</div>})}</div>
          <div className="nlp-capabilities"><b>Runtime capabilities</b><span>Sentence tokens: {analysis.capabilities.sentence_tokenization}</span><span>Word tokens: {analysis.capabilities.word_tokenization}</span><span>Stop words: {analysis.capabilities.stop_words}</span><span>spaCy: {analysis.capabilities.spacy_model}</span></div>
          {analysis.warnings?.length > 0 && <div className="nlp-warnings" role="status">{analysis.warnings.map(warning => <p key={warning}><CircleAlert size={13}/>{warning}</p>)}</div>}
        </Panel>

        <div className="ws-stats-grid nlp-real-metrics"><StatCard label="Total words" value={analysis.statistics.word_count} Icon={BookOpen} footnote="Scientific analysis text; references excluded when detected"/><StatCard label="Unique words" value={analysis.statistics.unique_word_count} Icon={TextSearch} tone="cyan" footnote="Case-insensitive count"/><StatCard label="Sentences" value={analysis.statistics.sentence_count} Icon={Activity} tone="violet" footnote="Detected sentence units"/><StatCard label="Avg. sentence length" value={`${analysis.statistics.average_sentence_length} words`} Icon={Layers3} tone="green" footnote="Average tokens per sentence"/><StatCard label="Keywords" value={analysis.keywords.length} Icon={FlaskConical} footnote="Filtered terms and repeated phrases"/><StatCard label="Named entities" value={analysis.entities.length} Icon={Braces} tone="cyan" footnote="Filtered spaCy predictions"/></div>

        <Panel title="Document metadata" subtitle="Values are labeled by source; inferred fields may be incomplete and unavailable fields are left blank.">
          <div className="nlp-metadata-grid">{[
            ['Research paper title', analysis.metadata?.title, analysis.metadata?.title_source],
            ['Authors', analysis.metadata?.authors, analysis.metadata?.authors_source],
            ['Publication year', analysis.metadata?.publication_year, analysis.metadata?.publication_year_source],
            ['DOI', analysis.metadata?.doi, analysis.metadata?.doi_source],
            ['Journal or conference', analysis.metadata?.journal_or_conference, analysis.metadata?.venue_source],
            ['Category', analysis.metadata?.category, analysis.metadata?.category_source],
          ].map(([label, value, source]) => <div key={label}><span>{label}</span><b>{value || 'Unavailable'}</b><small>{String(source || 'unavailable').replaceAll('_', ' ')}</small></div>)}</div>
          {analysis.metadata?.author_keywords?.length > 0 && <div className="nlp-author-keywords"><b>Author-provided keywords</b><div>{analysis.metadata.author_keywords.map(value => <span key={value}>{value}</span>)}</div></div>}
        </Panel>

        <div className="nlp-analysis-grid">
          <Panel title="Ranked keywords" subtitle="Term frequency in this document; frequency is not scientific importance."><NlpKeywordChart data={analysis.keywords}/><div className="nlp-keyword-list">{analysis.keywords.slice(0, 12).map(item => <div key={item.term}><b>{item.rank}. {item.term}</b><span>{item.frequency} occurrences · {(item.relative_frequency * 100).toFixed(2)}%</span></div>)}</div></Panel>
          <Panel title="Named entities" subtitle="Filtered spaCy labels. Automated predictions are not verified facts." action={<label className="nlp-entity-filter"><Filter size={13}/><select aria-label="Filter named entities by type" value={entityFilter} onChange={event => setEntityFilter(event.target.value)}><option value="">All types</option>{entityLabels.map(label => <option key={label} value={label}>{label}</option>)}</select></label>}>
            <label className="nlp-entity-search"><span>Search entity names</span><input value={entitySearch} onChange={event => {setEntitySearch(event.target.value); setEntityLimit(24)}} placeholder="Search entities"/></label>
            {analysis.capabilities.named_entity_recognition ? visibleEntities.length ? <><p className="nlp-result-count">Showing {Math.min(entityLimit, visibleEntities.length)} of {visibleEntities.length} entities. Automated labels require review.</p><div className="nlp-entity-list">{visibleEntities.slice(0, entityLimit).map(entity => <article className="nlp-entity-card" key={`${entity.label}-${entity.text}`}><div><b>{entity.text}</b><span>{entity.label}</span></div><strong>{entity.count} occurrences</strong>{entity.contexts?.length > 0 && <details><summary>View source context ({Math.min(entity.contexts.length, 2)})</summary>{entity.contexts.slice(0, 2).map((context, index) => <p key={`${entity.text}-${index}`}>{context}{entity.source_pages?.[index] && <small> · Page {entity.source_pages[index]}</small>}</p>)}</details>}</article>)}</div>{visibleEntities.length > entityLimit && <button className="ws-button ws-button-ghost nlp-show-more" type="button" onClick={() => setEntityLimit(value => Math.min(value + 24, visibleEntities.length))}>Show 24 more entities</button>}</> : <p className="nlp-muted">No supported named entities were detected for this filter.</p> : <p className="nlp-muted">spaCy NER is unavailable. Install the English model using the backend setup instructions to enable entity extraction.</p>}
            {analysis.entity_review?.length > 0 && <details className="nlp-review-details"><summary>{analysis.entity_review.length} model predictions excluded or merged by scientific filters</summary><p>These diagnostics are not accepted entities.</p><div>{analysis.entity_review.slice(0, 30).map((item, index) => <span key={`${item.text}-${item.reason}-${index}`}>{item.text} · {item.model_label} · {item.reason.replaceAll('_', ' ')} ({item.count})</span>)}</div></details>}
          </Panel>
        </div>

        <Panel title="Technical concepts" subtitle="Context-supported noun phrases and abbreviations found in the analysis text. The broad subtype does not imply a more specific validated class.">
          {analysis.technical_concepts?.length ? <div className="nlp-concept-grid">{analysis.technical_concepts.slice(0, 60).map((concept, index) => <article key={`${concept.text}-${index}`}><header><b>{concept.text}</b><span>{concept.subtype?.replaceAll('_', ' ') || 'technical concept'}</span><small>{concept.count} mentions</small></header>{concept.contexts?.map((context, contextIndex) => <p key={`${index}-${contextIndex}`}>{context}{concept.source_pages?.[contextIndex] && <small> · Page {concept.source_pages[contextIndex]}</small>}</p>)}</article>)}</div> : <p className="nlp-muted">No context-supported technical concepts were detected.</p>}
        </Panel>

        <Panel title="Detected paper sections" subtitle="Section boundaries are heuristic and retain approximate page locations. Extracted source text and the semantic index are unchanged.">
          {analysis.sections?.length ? <div className="nlp-section-list">{analysis.sections.map((section, index) => <span key={`${section.name}-${section.page_start}-${index}`}><b>{section.name.replaceAll('_', ' ')}</b><small>Pages {section.page_start}{section.page_end !== section.page_start ? `–${section.page_end}` : ''}</small></span>)}</div> : <p className="nlp-muted">No recognized section headings were detected.</p>}
        </Panel>

        <div className="ws-overview-grid nlp-analysis-grid">
          <Panel title="Text processing samples" subtitle="Original extracted text is unchanged; samples are capped for display.">
            <div className="nlp-preview-columns"><section><label>ORIGINAL TEXT · PAGE 1</label><pre>{originalPreview.slice(0, 1600) || 'No selectable text preview.'}</pre></section><section><label>NORMALIZED TEXT PREVIEW</label><pre>{analysis.processed_text_preview || 'No normalized text.'}</pre></section></div>
            <div className="nlp-sample-section"><h4>Sentence samples</h4><SampleList items={analysis.tokenization.sentences_sample}/></div>
            <div className="nlp-sample-section"><h4>Original word tokens</h4><SampleList items={analysis.tokenization.original_tokens_sample}/></div>
            <div className="nlp-preview-columns nlp-token-columns"><section><h4>After stop-word removal <small>{analysis.stop_words.stop_word_count} removed · {analysis.stop_words.meaningful_token_count} retained</small></h4><SampleList items={analysis.stop_words.filtered_tokens_sample}/></section><section><h4>Porter stemming</h4><div className="nlp-pair-list">{analysis.stemming.sample.map(item => <span key={`${item.original}-${item.stem}`}>{item.original} <ArrowRight size={11}/> {item.stem}</span>)}</div></section></div>
            <div className="nlp-sample-section"><h4>Lemmatization and part of speech</h4>{analysis.lemmatization.available ? <div className="nlp-lemma-list">{analysis.lemmatization.sample.map(item => <span key={`${item.token}-${item.part_of_speech}`}><b>{item.token}</b><ArrowRight size={11}/>{item.lemma}<small>{item.part_of_speech}</small></span>)}</div> : <p className="nlp-muted">Lemmatization is unavailable because the spaCy English model is not installed.</p>}</div>
          </Panel>
          <Panel title="Abstract analysis" subtitle="Detected from an explicitly labeled Abstract section">
            {analysis.abstract_analysis.found ? <><div className="nlp-abstract-status"><Check size={14}/>Abstract detected · {analysis.abstract_analysis.word_count} words</div><blockquote className="nlp-abstract-text">{analysis.abstract_analysis.text}</blockquote><h4>Abstract key terms</h4><SampleList items={analysis.abstract_analysis.key_terms.map(item => `${item.term} (${item.frequency})`)}/>{analysis.abstract_analysis.objective_candidates?.length > 0 && <><h4>Text-supported objective candidates</h4><ul className="nlp-objective-list">{analysis.abstract_analysis.objective_candidates.map((item, index) => <li key={`${index}-${item}`}>{item}</li>)}</ul></>}</> : <div className="nlp-unavailable"><CircleAlert size={15}/><span>{analysis.abstract_analysis.message || 'No clearly labeled abstract was detected.'}</span></div>}
          </Panel>
        </div>

        <div className="ws-overview-grid nlp-analysis-grid">
          <Panel title="Document TF-IDF" subtitle={analysis.tfidf.explanation}><div className="nlp-tfidf-list">{analysis.tfidf.terms.map(item => <div key={item.term}><b>{item.term}</b><span>{item.score.toFixed(4)}</span><i><span style={{ width: `${Math.max(2, Math.min(100, item.score * 100))}%` }}/></i></div>)}{analysis.tfidf.terms.length === 0 && <p className="nlp-muted">No usable terms for TF-IDF analysis.</p>}</div></Panel>
          <Panel title="Corpus-relative TF-IDF" subtitle="Select two or more papers to compare term weights across this document set.">
            <div className="nlp-corpus-picker">{documents.filter(document => document.has_extracted_text).map(document => <label key={document.id}><input type="checkbox" checked={corpusIds.includes(document.id)} onChange={() => toggleCorpusDocument(document.id)}/><span>{document.title}<small>{document.original_filename}</small></span></label>)}</div>
            {documents.every(document => !document.has_extracted_text) && <p className="nlp-muted">No uploaded documents have selectable text.</p>}
            <button className="ws-button ws-button-primary" onClick={runCorpusTfidf} disabled={corpusIds.length < 2 || runningCorpus}>{runningCorpus ? <><LoaderCircle size={14} className="spin-icon"/>Comparing</> : <>Run corpus TF-IDF <ArrowRight size={14}/></>}</button>
            {corpusError && <p className="nlp-inline-error" role="alert">{corpusError}</p>}
            {corpusResult && <div className="nlp-corpus-results"><p>{corpusResult.explanation}</p>{corpusResult.documents.map(document => <section key={document.document_id}><b>{document.title}</b><SampleList items={document.terms.slice(0, 10).map(item => `${item.term} · ${item.score.toFixed(4)}`)}/></section>)}</div>}
          </Panel>
        </div>
      </>}
    </>}
  </div>
}
