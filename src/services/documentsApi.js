import axios from 'axios'
import { IS_SHOWCASE_MODE, IS_REMOTE_MODE } from './appMode.js'
import { apiErrorMessage } from './apiErrors.js'
import { cacheRequestValue, cachedRequest, invalidateRequestCache, peekCached, requestCacheKey } from './requestCache.js'

export const API_BASE_URL = IS_SHOWCASE_MODE || IS_REMOTE_MODE ? null : (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000')
export const apiClient = axios.create({ ...(API_BASE_URL ? { baseURL: API_BASE_URL } : {}), timeout: 30000 })
apiClient.interceptors.request.use(config => {
  if (IS_SHOWCASE_MODE) {
    const error = new Error('Backend operations are disabled in the read-only showcase.')
    error.code = 'CONTEXTIQ_SHOWCASE_READ_ONLY'
    return Promise.reject(error)
  }
  return config
})
const activeAnalysisRuns = new Set()
const axiosGet = apiClient.get.bind(apiClient)
apiClient.get = (url, config = {}) => {
  if (config.cache === false) { const { cache, ...uncached } = config; return axiosGet(url, uncached) }
  if (/\/text(?:\?|$)/.test(url) || /\/analysis(?:\?|$)/.test(url) || /\/chunks(?:\?|$)/.test(url) || /\/messages(?:\?|$)/.test(url)) return axiosGet(url, config)
  if (/\/(?:knowledge|trends|research-gaps)\/runs\/[^/?]+(?:\?|$)/.test(url) || /\/semantic\/index\/status\/[^/?]+(?:\?|$)/.test(url) || (url.includes('/api/comparisons/') && !url.endsWith('/candidates'))) return axiosGet(url, config)
  const params = config.params || {}
  const key = requestCacheKey(url, params)
  const ttl = url.includes('/assistant/status') ? 5000 : url.includes('/assistant/models') ? 30000 : 30000
  const { signal, ...sharedConfig } = config
  return cachedRequest(key, () => axiosGet(url, sharedConfig), ttl)
}

function invalidateForMutation(url) {
  if (url.includes('/documents') || url.includes('/nlp') || url.includes('/semantic')) {
    invalidateRequestCache(key => /documents|nlp|semantic|comparisons|knowledge|trends|research-gaps|dashboard/.test(key))
  } else if (url.includes('/knowledge')) invalidateRequestCache(key => /knowledge|dashboard|research-gaps/.test(key))
  else if (url.includes('/trends')) invalidateRequestCache(key => /trends|dashboard|research-gaps/.test(key))
  else if (url.includes('/research-gaps')) invalidateRequestCache(key => /research-gaps|dashboard/.test(key))
  else if (url.includes('/comparisons')) invalidateRequestCache(key => /comparisons|dashboard|research-gaps/.test(key))
}

function invalidateRunLists(family) {
  const prefixes = {
    comparisons: ['/api/comparisons?', '/api/comparisons/candidates?', '/api/dashboard/'],
    knowledge: ['/api/knowledge/runs?', '/api/knowledge/candidates?', '/api/dashboard/'],
    trends: ['/api/trends/runs?', '/api/trends/candidates?', '/api/dashboard/'],
    'research-gaps': ['/api/research-gaps/runs?', '/api/research-gaps/candidates?', '/api/dashboard/'],
  }[family] || []
  invalidateRequestCache(key => prefixes.some(prefix => key.startsWith(prefix)))
}

function getAnalysisRun(family, id, config, terminalStatuses) {
  const url = family === 'comparisons'
    ? `/api/comparisons/${encodeURIComponent(id)}`
    : `/api/${family}/runs/${encodeURIComponent(id)}`
  const key = requestCacheKey(url, config.params || {})
  const cached = peekCached(key)
  const reusable = terminalStatuses.includes(cached?.data?.status)
  const fetchLatest = () => axiosGet(url, { timeout: 30000, ...config }).then(response => {
    const status = response.data?.status
    if (!terminalStatuses.includes(status)) activeAnalysisRuns.add(id)
    else {
      if (activeAnalysisRuns.delete(id)) invalidateRunLists(family)
      cacheRequestValue(key, response, 60000)
    }
    return response
  })
  return (reusable ? cachedRequest(key, fetchLatest, 60000) : fetchLatest()).then(response => response.data)
}

export const documentsApi = {
  health: () => apiClient.get('/api/health').then(r => r.data),
  list: params => apiClient.get('/api/documents', { params }).then(r => r.data),
  stats: () => apiClient.get('/api/documents/stats').then(r => r.data),
  detail: id => apiClient.get(`/api/documents/${encodeURIComponent(id)}`).then(r => r.data),
  text: (id, params) => apiClient.get(`/api/documents/${encodeURIComponent(id)}/text`, { params }).then(r => r.data),
  upload: (file, fields = {}, onUploadProgress) => {
    const body = new FormData()
    body.append('file', file)
    if (fields.title) body.append('title', fields.title)
    if (fields.category) body.append('category', fields.category)
    return apiClient.post('/api/documents/upload', body, { onUploadProgress }).then(r => { invalidateForMutation('/api/documents'); return r.data })
  },
  remove: id => apiClient.delete(`/api/documents/${encodeURIComponent(id)}`).then(r => { invalidateForMutation('/api/documents'); return r }),
}

export const nlpApi = {
  analyze: (id, params) => apiClient.post(`/api/nlp/documents/${encodeURIComponent(id)}/analyze`, null, { params, timeout: 120000 }).then(r => { invalidateForMutation('/api/nlp'); return r.data }),
  analysis: id => apiClient.get(`/api/nlp/documents/${encodeURIComponent(id)}/analysis`).then(r => r.data),
  keywords: (id, params) => apiClient.get(`/api/nlp/documents/${encodeURIComponent(id)}/keywords`, { params }).then(r => r.data),
  entities: (id, params) => apiClient.get(`/api/nlp/documents/${encodeURIComponent(id)}/entities`, { params }).then(r => r.data),
  statistics: id => apiClient.get(`/api/nlp/documents/${encodeURIComponent(id)}/statistics`).then(r => r.data),
  abstract: id => apiClient.get(`/api/nlp/documents/${encodeURIComponent(id)}/abstract`).then(r => r.data),
  corpusTfidf: document_ids => apiClient.post('/api/nlp/corpus/tfidf', { document_ids }).then(r => r.data),
}

export const semanticApi = {
  modelStatus: () => apiClient.get('/api/semantic/model-status').then(r => r.data),
  listIndexes: params => apiClient.get('/api/semantic/indexes', { params }).then(r => r.data),
  index: id => apiClient.post(`/api/semantic/index/${encodeURIComponent(id)}`).then(r => { invalidateForMutation('/api/semantic'); return r.data }),
  reindex: id => apiClient.post(`/api/semantic/reindex/${encodeURIComponent(id)}`).then(r => { invalidateForMutation('/api/semantic'); return r.data }),
  indexStatus: id => apiClient.get(`/api/semantic/index/status/${encodeURIComponent(id)}`).then(r => { if (['indexed','failed','completed'].includes(r.data?.status)) invalidateForMutation('/api/semantic'); return r.data }),
  documentIndex: id => apiClient.get(`/api/semantic/documents/${encodeURIComponent(id)}/index`).then(r => r.data),
  chunks: (id, params) => apiClient.get(`/api/semantic/documents/${encodeURIComponent(id)}/chunks`, { params }).then(r => r.data),
  removeIndex: id => apiClient.delete(`/api/semantic/index/${encodeURIComponent(id)}`).then(r => { invalidateForMutation('/api/semantic'); return r }),
  search: request => apiClient.post('/api/semantic/search', request).then(r => r.data),
}

export const assistantApi = {
  status: (config = {}) => apiClient.get('/api/assistant/status', { timeout: 5000, ...config }).then(r => r.data),
  models: () => apiClient.get('/api/assistant/models', { timeout: 5000 }).then(r => r.data),
  health: () => apiClient.get('/api/assistant/health', { timeout: 5000 }).then(r => r.data),
  chat: request => apiClient.post('/api/assistant/chat', request, { timeout: 400000 }).then(r => r.data).then(value => { invalidateRequestCache(key => key.includes('/assistant/conversations')); return value }, error => { invalidateRequestCache(key => key.includes('/assistant/conversations')); throw error }),
  conversations: params => apiClient.get('/api/assistant/conversations', { params }).then(r => r.data),
  createConversation: () => apiClient.post('/api/assistant/conversations').then(r => r.data).then(value => { invalidateRequestCache(key => key.includes('/assistant/conversations')); return value }),
  messages: (id, params, cache = true) => apiClient.get(`/api/assistant/conversations/${encodeURIComponent(id)}/messages`, { params, cache }).then(r => r.data),
  renameConversation: (id, title) => apiClient.patch(`/api/assistant/conversations/${encodeURIComponent(id)}`, { title }).then(r => r.data).then(value => { invalidateRequestCache(key => key.includes('/assistant/conversations')); return value }),
  deleteConversation: id => apiClient.delete(`/api/assistant/conversations/${encodeURIComponent(id)}`).then(value => { invalidateRequestCache(key => key.includes('/assistant/conversations')); return value }),
}

export const comparisonApi = {
  candidates: config => apiClient.get('/api/comparisons/candidates', config).then(r => r.data),
  create: (document_ids, include_ai_synthesis = true) => apiClient.post('/api/comparisons', { document_ids, include_ai_synthesis }, { timeout: 30000 }).then(r => { invalidateForMutation('/api/comparisons'); activeAnalysisRuns.add(r.data?.comparison_id); return r.data }),
  list: config => apiClient.get('/api/comparisons', { timeout: 15000, ...config }).then(r => r.data),
  get: (id, config = {}) => {
    return getAnalysisRun('comparisons', id, config, ['completed', 'failed'])
  },
  remove: id => apiClient.delete(`/api/comparisons/${encodeURIComponent(id)}`).then(r => { invalidateForMutation('/api/comparisons'); return r }),
}

export const knowledgeApi = {
  candidates: config => apiClient.get('/api/knowledge/candidates', config).then(r => r.data),
  extract: options => apiClient.post('/api/knowledge/extract', options, { timeout: 30000 }).then(r => { invalidateForMutation('/api/knowledge'); activeAnalysisRuns.add(r.data?.run_id); return r.data }),
  runs: config => apiClient.get('/api/knowledge/runs', { timeout: 15000, ...config }).then(r => r.data),
  run: (id, config = {}) => getAnalysisRun('knowledge', id, config, ['completed','completed_with_warnings','failed']),
  graph: (id, config) => apiClient.get(`/api/knowledge/runs/${encodeURIComponent(id)}/graph`, { timeout: 30000, ...config }).then(r => r.data),
}

export const trendsApi = {
  candidates: config => apiClient.get('/api/trends/candidates', config).then(r => r.data),
  analyze: options => apiClient.post('/api/trends/analyze', options, { timeout: 30000 }).then(r => { invalidateForMutation('/api/trends'); activeAnalysisRuns.add(r.data?.run_id); return r.data }),
  runs: config => apiClient.get('/api/trends/runs', { timeout: 15000, ...config }).then(r => r.data),
  run: (id, config = {}) => getAnalysisRun('trends', id, config, ['completed','completed_with_warnings','failed']),
}

export const researchGapsApi = {
  candidates: config => apiClient.get('/api/research-gaps/candidates', config).then(r => r.data),
  analyze: options => apiClient.post('/api/research-gaps/analyze', options, { timeout: 30000 }).then(r => { invalidateForMutation('/api/research-gaps'); activeAnalysisRuns.add(r.data?.run_id); return r.data }),
  runs: config => apiClient.get('/api/research-gaps/runs', { timeout: 15000, ...config }).then(r => r.data),
  run: (id, config = {}) => getAnalysisRun('research-gaps', id, config, ['completed','completed_with_warnings','failed']),
}

export const dashboardApi = {
  overview: params => apiClient.get('/api/dashboard/overview', { params }).then(r => r.data),
}

export { apiErrorMessage }
