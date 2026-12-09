import test from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'

const [styles, knowledgeStyles, knowledge, nlp, gaps, trends, compare, workspaceLayout] = await Promise.all([
  readFile(new URL('../../src/styles/workspaceRefinement.css', import.meta.url), 'utf8'),
  readFile(new URL('../../src/styles/knowledge.css', import.meta.url), 'utf8'),
  readFile(new URL('../../src/pages/workspace/KnowledgePage.jsx', import.meta.url), 'utf8'),
  readFile(new URL('../../src/pages/workspace/NLPPage.jsx', import.meta.url), 'utf8'),
  readFile(new URL('../../src/pages/workspace/ResearchGapsPage.jsx', import.meta.url), 'utf8'),
  readFile(new URL('../../src/pages/workspace/TrendsPage.jsx', import.meta.url), 'utf8'),
  readFile(new URL('../../src/pages/workspace/ComparePage.jsx', import.meta.url), 'utf8'),
  readFile(new URL('../../src/components/workspace/WorkspaceLayout.jsx', import.meta.url), 'utf8'),
])

test('Research Trends and Research Gaps browser routes resolve to their workspace pages', async () => {
  const app = await readFile(new URL('../../src/App.jsx', import.meta.url), 'utf8')
  assert.match(app, /path="trends" element={<TrendsPage\/>}/)
  assert.match(app, /path="research-gaps" element={<ResearchGapsPage\/>}/)
  assert.match(app, /path="gaps" element={<ResearchGapsPage\/>}/)
  assert.match(workspaceLayout, /'\/app\/gaps':'Research Gap Candidates'/)
})

test('saved analytics history keeps loading and request failures distinct from empty history', () => {
  assert.match(knowledge, /loading \? <p className="knowledge-muted" role="status">Loading saved knowledge runs/)
  assert.match(trends, /loading \? <p className="trends-muted" role="status">Loading saved trend runs/)
  assert.match(gaps, /loading \? <div className="gap-muted" role="status">Loading saved research-gap runs/)
  assert.match(knowledge, /: history\.length \? <div className="knowledge-run-history">/)
  assert.match(trends, /: runs\.length \? <div className="trends-run-history">/)
  assert.match(gaps, /: !history\.length \? <div className="gap-muted">No saved research-gap runs yet/)
})

test('Knowledge Discovery has styled responsive paper choices and explicit selection search', () => {
  assert.match(styles, /\.knowledge-paper-picker\s*\{[^}]*grid-template-columns:\s*repeat\(2,\s*minmax\(0,\s*1fr\)\)/s)
  assert.match(styles, /\.knowledge-paper-option\s*\{[^}]*align-items:\s*start/s)
  assert.match(knowledge, /aria-label="Filter research papers"/)
  assert.match(knowledge, /knowledge-run-history[\s\S]*Open result/)
})

test('Knowledge graph supports filtering, fit, selected evidence, and a readable subset view', () => {
  assert.match(knowledge, /aria-label="Search graph nodes"/)
  assert.match(knowledge, /Balanced 24/)
  assert.match(knowledge, /value="co_occurs_with"/)
  assert.match(knowledge, /value="methodology_context_mention"/)
  assert.match(knowledge, /Fit to view/)
  assert.match(knowledge, /sharedOnly/)
  assert.match(knowledge, /selectedConnections/)
  assert.match(knowledge, /Observed aliases/)
  assert.match(knowledge, /detected_sections/)
  assert.match(knowledge, /NLP v2 author keyword/)
  assert.match(knowledgeStyles, /\.knowledge-concept-row\s*\{[^}]*background:#101827/s)
  assert.match(knowledgeStyles, /\.knowledge-connected-item/)
})

test('NLP entity output is bounded and source context can be expanded', () => {
  assert.match(styles, /\.nlp-analysis-grid\s*\{[^}]*grid-template-columns:\s*minmax\(0,\s*1fr\)/s)
  assert.match(nlp, /visibleEntities\.slice\(0, entityLimit\)/)
  assert.match(nlp, /<details><summary>View source context/)
})

test('NLP accuracy view labels metadata sources and separates concepts, sections, and reviewed predictions', () => {
  assert.match(nlp, /Panel title="Document metadata"/)
  assert.match(nlp, /Panel title="Technical concepts"/)
  assert.match(nlp, /Panel title="Detected paper sections"/)
  assert.match(nlp, /entity_review\?\.length/)
  assert.match(nlp, /source_pages/)
  assert.match(styles, /\.nlp-metadata-grid/)
  assert.match(styles, /\.nlp-concept-grid/)
})

test('Research-gap evidence uses expandable source cards and full-width result flow', () => {
  assert.match(styles, /\.gap-results-grid\s*\{[^}]*grid-template-columns:\s*minmax\(0,\s*1fr\)/s)
  assert.match(gaps, /<details key=\{item\.evidence_id\}>[\s\S]*item\.excerpt/)
})

test('Trends labels are user-facing and chart cluster styles match the rendered class', () => {
  assert.match(trends, /className="trend-cluster-grid"/)
  assert.match(styles, /\.trend-cluster-grid\s*>\s*article/)
  assert.doesNotMatch(trends, /STAGE 7\.3/i)
})

test('sample paper comparisons remain available in a collapsed demo section', () => {
  assert.match(compare, /<details className="compare-demo-disclosure">/)
  assert.match(compare, /Built-in examples only/)
})

test('real paper comparisons expose structured-only mode and transparent evidence/similarity results', () => {
  assert.match(compare, /comparison-ai-toggle/)
  assert.match(compare, /includeAiSynthesis/)
  assert.match(compare, /evidence by comparison dimension/i)
  assert.match(compare, /Not established from available evidence/)
  assert.match(compare, /activeComparison\.similarity_interpretation/)
  assert.match(styles, /\.comparison-dimension-grid/)
  assert.match(styles, /\.comparison-synthesis-status/)
  assert.match(styles, /\.compare-demo-disclosure:not\(\[open\]\) > \.compare-demo-content\s*\{\s*display:\s*none/)
})

test('mobile layouts and keyboard focus styles are declared', () => {
  assert.match(styles, /@media\s*\(max-width:\s*760px\)/)
  assert.match(styles, /button:focus-visible[\s\S]*outline:\s*2px/)
})
