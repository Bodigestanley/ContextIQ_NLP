import { useSyncExternalStore } from 'react'
import { assistantApi } from './documentsApi.js'
import { IS_SHOWCASE_MODE } from './appMode.js'

let state = { phase: 'checking', value: null, updatedAt: null, error: null, stale: false }
let pending
const listeners = new Set()
const emit = () => listeners.forEach(listener => listener())

export function getServiceStatus() { return state }
export function subscribeServiceStatus(listener) { listeners.add(listener); return () => listeners.delete(listener) }
export function useServiceStatus() { return useSyncExternalStore(subscribeServiceStatus, getServiceStatus, getServiceStatus) }

export function refreshServiceStatus() {
  if (IS_SHOWCASE_MODE) {
    state = { phase: 'showcase', value: { rag_available: false, showcase: true }, updatedAt: null, error: null, stale: false }
    emit()
    return Promise.resolve(state)
  }
  if (pending) return pending
  if (!state.value) { state = { ...state, phase: 'checking' }; emit() }
  pending = assistantApi.status({ cache: false }).then(value => {
    if (value.ollama_state === 'unreachable' && state.value) {
      state = { ...state, phase: 'unreachable', error: value.message || 'Service status is temporarily unavailable.', stale: true }
      emit(); return state
    }
    state = { phase: value.ollama_state === 'unreachable' ? 'unreachable' : value.rag_available ? 'ready' : 'degraded', value, updatedAt: Date.now(), error: value.ollama_state === 'unreachable' ? value.message : null, stale: false }
    emit(); return state
  }).catch(error => {
    if (error?.response?.status === 429) {
      state = { ...state, phase: 'rate_limited', error: 'Status checks are temporarily rate limited; showing the last known status.', stale: Boolean(state.value) }
      emit()
      return state
    }
    state = state.value
      ? { ...state, phase: 'unreachable', error: 'Service status is temporarily unreachable; showing last known status.', stale: true }
      : { phase: 'unreachable', value: null, updatedAt: null, error: 'Service status is temporarily unreachable.', stale: false }
    emit(); return state
  }).finally(() => { pending = null })
  return pending
}
