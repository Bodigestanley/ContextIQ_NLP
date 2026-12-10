const requestedMode = import.meta.env.MODE === 'showcase'
  ? 'showcase'
  : import.meta.env.MODE === 'remote'
    ? 'remote'
    : (import.meta.env.VITE_APP_MODE || 'local')

if (!['local', 'showcase', 'remote'].includes(requestedMode)) {
  throw new Error(`Unsupported ContextIQ execution mode: ${requestedMode}`)
}

export const APP_MODE = requestedMode
export const IS_SHOWCASE_MODE = APP_MODE === 'showcase'
export const IS_REMOTE_MODE = APP_MODE === 'remote'
