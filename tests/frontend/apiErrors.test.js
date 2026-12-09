import test from 'node:test'
import assert from 'node:assert/strict'
import { apiErrorMessage, requireItems } from '../../src/services/apiErrors.js'

test('incomplete collection responses fail with an actionable message', () => {
  assert.throws(() => requireItems(null, 'paper readiness'), /response was incomplete/i)
  assert.throws(() => requireItems({ items: null }, 'saved runs'), /response was incomplete/i)
  assert.deepEqual(requireItems({ items: [] }, 'paper readiness'), [])
})

test('validation errors with structured details become safe readable strings', () => {
  const message = apiErrorMessage({
    response: { status: 422, data: { detail: [{ loc: ['body', 'document_ids'], msg: 'field required' }] } },
  })
  assert.equal(message, 'body.document_ids: field required')
  assert.equal(typeof message, 'string')
})

test('server failures do not expose response internals', () => {
  assert.equal(apiErrorMessage({ response: { status: 500, data: { detail: 'C:\\private\\traceback.py:100' } } }), 'The server could not complete this request. Please retry.')
})

test('timeouts and network failures have distinct user messages', () => {
  assert.match(apiErrorMessage({ code: 'ECONNABORTED' }), /timed out/i)
  assert.match(apiErrorMessage({ request: {} }), /backend is currently unavailable/i)
})

test('empty or non-Axios failures still produce renderable strings', () => {
  for (const value of [null, undefined, {}, { response: { data: { detail: { unexpected: true } } } }]) {
    assert.equal(typeof apiErrorMessage(value), 'string')
  }
})
