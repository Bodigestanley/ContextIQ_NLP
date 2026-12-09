import test from 'node:test'
import assert from 'node:assert/strict'
import { hasWorkspacePreference, readWorkspacePreference, writeWorkspacePreference } from '../../src/services/workspacePreferences.js'

function withStorage(run) {
  const values = new Map()
  const previous = globalThis.localStorage
  globalThis.localStorage = {
    getItem: key => values.has(key) ? values.get(key) : null,
    setItem: (key, value) => values.set(key, String(value)),
    removeItem: key => values.delete(key),
  }
  try { run(values) } finally {
    if (previous === undefined) delete globalThis.localStorage
    else globalThis.localStorage = previous
  }
}

test('workspace selection and active result preferences restore from local storage', () => withStorage(() => {
  const selectedIds = ['paper-a', 'paper-b']
  assert.equal(writeWorkspacePreference('knowledge.selectedIds', selectedIds), true)
  assert.equal(writeWorkspacePreference('knowledge.activeRunId', 'run-123'), true)
  assert.deepEqual(readWorkspacePreference('knowledge.selectedIds', []), selectedIds)
  assert.equal(readWorkspacePreference('knowledge.activeRunId', ''), 'run-123')
  assert.equal(hasWorkspacePreference('knowledge.selectedIds'), true)
}))

test('invalid saved preference JSON falls back without throwing', () => withStorage(values => {
  values.set('contextiq.workspace.trends.selectedIds', '{invalid')
  assert.deepEqual(readWorkspacePreference('trends.selectedIds', []), [])
  assert.equal(hasWorkspacePreference('trends.selectedIds'), true)
}))

test('disabled or full browser storage fails safely', () => {
  const previous = globalThis.localStorage
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, get() { throw new Error('blocked') } })
  try {
    assert.equal(writeWorkspacePreference('assistant.topK', 5), false)
    assert.equal(readWorkspacePreference('assistant.topK', 5), 5)
    assert.equal(hasWorkspacePreference('assistant.topK'), false)
  } finally {
    if (previous === undefined) delete globalThis.localStorage
    else Object.defineProperty(globalThis, 'localStorage', { configurable: true, writable: true, value: previous })
  }
})
