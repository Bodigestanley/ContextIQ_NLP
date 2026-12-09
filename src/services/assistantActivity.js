import { useSyncExternalStore } from 'react'

let current = null
const listeners = new Set()
const emit = () => listeners.forEach(listener => listener())
export function getAssistantActivity() { return current }
export function useAssistantActivity() { return useSyncExternalStore(listener => { listeners.add(listener); return () => listeners.delete(listener) }, getAssistantActivity, getAssistantActivity) }
export function beginAssistantActivity(conversationId, question) { current = { conversationId, question, startedAt: Date.now() }; emit() }
export function finishAssistantActivity(conversationId) { if (current?.conversationId === conversationId) { current = null; emit() } }
