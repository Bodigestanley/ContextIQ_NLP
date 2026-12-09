import { useEffect, useState } from 'react'

const PREFIX = 'contextiq.workspace.'
export function hasWorkspacePreference(key) { try { return localStorage.getItem(PREFIX + key) != null } catch { return false } }

export function readWorkspacePreference(key, fallback) {
  try {
    const raw = localStorage.getItem(PREFIX + key)
    return raw == null ? fallback : JSON.parse(raw)
  } catch { return fallback }
}

export function writeWorkspacePreference(key, value) {
  try { localStorage.setItem(PREFIX + key, JSON.stringify(value)); return true }
  catch { return false }
}

export function useWorkspacePreference(key, fallback, validate = value => value) {
  const [value, setValue] = useState(() => validate(readWorkspacePreference(key, fallback)))
  useEffect(() => {
    writeWorkspacePreference(key, value)
  }, [key, value])
  return [value, setValue]
}
