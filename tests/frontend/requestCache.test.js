import test from 'node:test'
import assert from 'node:assert/strict'
import { cachedRequest, invalidateRequestCache, peekCached, requestCacheKey, resetRequestCacheForTests } from '../../src/services/requestCache.js'

test('successful GET responses are reused across route consumers', async () => {
  resetRequestCacheForTests(); let calls = 0
  const key = requestCacheKey('/api/documents', { offset: 0, sort: 'newest' })
  const first = await cachedRequest(key, async () => ({ count: ++calls }))
  const second = await cachedRequest(key, async () => ({ count: ++calls }))
  assert.deepEqual(first, { count: 1 }); assert.deepEqual(second, first); assert.equal(calls, 1)
})

test('identical in-flight requests are deduplicated', async () => {
  resetRequestCacheForTests(); let calls = 0
  const key = 'same-query'
  const loader = async () => { calls += 1; await new Promise(resolve => setTimeout(resolve, 10)); return ['data'] }
  const [a,b] = await Promise.all([cachedRequest(key, loader), cachedRequest(key, loader)])
  assert.deepEqual(a,b); assert.equal(calls,1)
})

test('targeted invalidation permits a fresh response', async () => {
  resetRequestCacheForTests(); let value = 1
  await cachedRequest('documents', async () => value)
  invalidateRequestCache(key => key.startsWith('documents'))
  value = 2
  assert.equal(await cachedRequest('documents', async () => value),2)
})

test('a failed stale refresh keeps the previous successful response', async () => {
  resetRequestCacheForTests(); const key='stale'
  await cachedRequest(key, async () => ({ value: 'saved' }), 1)
  await new Promise(resolve => setTimeout(resolve, 4))
  assert.deepEqual(await cachedRequest(key, async () => { throw new Error('offline') }), { value: 'saved' })
  await new Promise(resolve => setTimeout(resolve, 0))
  assert.deepEqual(peekCached(key), { value: 'saved' })
})

test('invalidated in-flight responses cannot replace newer data', async () => {
  resetRequestCacheForTests(); let release
  const old = cachedRequest('race', () => new Promise(resolve => { release = resolve }))
  await Promise.resolve()
  invalidateRequestCache(key => key === 'race')
  const current = await cachedRequest('race', async () => 'new')
  release('old')
  await assert.rejects(old, /superseded/)
  assert.equal(current,'new'); assert.equal(peekCached('race'),'new')
})
