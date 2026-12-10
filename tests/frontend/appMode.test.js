import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

const modeSource = readFileSync(new URL('../../src/services/appMode.js', import.meta.url), 'utf8')
const apiSource = readFileSync(new URL('../../src/services/documentsApi.js', import.meta.url), 'utf8')

test('production remote build selects the remote execution mode', () => {
  assert.match(modeSource, /import\.meta\.env\.MODE === 'remote'[\s\S]*?'remote'/)
  assert.match(modeSource, /\['local', 'showcase', 'remote'\]/)
})

test('remote and showcase modes use same-origin or blocked API access', () => {
  assert.match(apiSource, /IS_SHOWCASE_MODE \|\| IS_REMOTE_MODE \? null/)
  assert.match(apiSource, /if \(IS_SHOWCASE_MODE\)/)
})
