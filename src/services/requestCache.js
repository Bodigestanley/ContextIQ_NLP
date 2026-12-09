const MAX_ENTRIES = 128
const DEFAULT_TTL_MS = 30000
const cache = new Map()
const inflight = new Map()
const generations = new Map()
const listeners = new Set()
const errorListeners = new Set()

function canonical(value) {
  if (Array.isArray(value)) return value.map(canonical)
  if (value && typeof value === 'object') return Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])]))
  return value
}

export function requestCacheKey(url, params = {}) {
  return `${url}?${JSON.stringify(canonical(params || {}))}`
}

function publish(key, entry) {
  for (const listener of listeners) listener(key, entry.value, entry.updatedAt)
}

function save(key, value, ttlMs) {
  const entry = { value, updatedAt: Date.now(), expiresAt: Date.now() + ttlMs }
  cache.delete(key)
  cache.set(key, entry)
  while (cache.size > MAX_ENTRIES) cache.delete(cache.keys().next().value)
  publish(key, entry)
  return entry
}
export function cacheRequestValue(key, value, ttlMs = DEFAULT_TTL_MS) { return save(key, value, ttlMs).value }

export function cachedRequest(key, loader, ttlMs = DEFAULT_TTL_MS) {
  const existing = cache.get(key)
  if (existing && existing.expiresAt > Date.now()) {
    cache.delete(key); cache.set(key, existing)
    return Promise.resolve(existing.value)
  }
  if (inflight.has(key)) return inflight.get(key)
  if (existing && existing.retryAfter > Date.now()) return Promise.resolve(existing.value)
  const generation = generations.get(key) || 0
  const request = Promise.resolve().then(loader).then(value => {
    if ((generations.get(key) || 0) !== generation) throw new Error('This response was superseded by a newer request.')
    save(key, value, ttlMs)
    return value
  }).catch(error => {
    const current = cache.get(key)
    if (current) {
      current.retryAfter = Date.now() + 5000
      for (const listener of errorListeners) listener(key, error)
    }
    throw error
  }).finally(() => { if (inflight.get(key) === request) inflight.delete(key) })
  inflight.set(key, request)
  if (existing) {
    request.catch(() => {})
    return Promise.resolve(existing.value)
  }
  return request
}

export function peekCached(key) { return cache.get(key)?.value }

export function subscribeRequestCache(listener) { listeners.add(listener); return () => listeners.delete(listener) }
export function subscribeRequestCacheErrors(listener) { errorListeners.add(listener); return () => errorListeners.delete(listener) }

export function invalidateRequestCache(predicate = () => true) {
  for (const key of [...cache.keys()]) if (predicate(key)) { cache.delete(key); generations.set(key, (generations.get(key) || 0) + 1) }
  for (const key of [...inflight.keys()]) if (predicate(key)) { generations.set(key, (generations.get(key) || 0) + 1); inflight.delete(key) }
}

export function requestCacheSize() { return cache.size }

export function resetRequestCacheForTests() { cache.clear(); inflight.clear(); generations.clear(); listeners.clear(); errorListeners.clear() }
