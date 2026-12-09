import test from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'

const source = await readFile(new URL('../../src/pages/workspace/AssistantPage.jsx', import.meta.url), 'utf8')

test('assistant busy state is declared after its persisted conversation state', () => {
  const conversationState = source.indexOf("useWorkspacePreference('assistant.conversationId'")
  const busyState = source.indexOf('const busy = localBusy || assistantActivity?.conversationId === conversationId')
  assert.ok(conversationState >= 0 && busyState > conversationState)
  assert.doesNotMatch(source, /\bsetBusy\s*\(/)
})
