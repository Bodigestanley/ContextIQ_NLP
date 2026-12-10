export function retryAfterMs(error, fallback = 0) {
  const seconds = Number(error?.response?.headers?.['retry-after'] || error?.response?.data?.detail?.retry_after)
  return Number.isFinite(seconds) && seconds > 0 ? Math.min(seconds * 1000, 60 * 60 * 1000) : fallback
}

export function apiErrorMessage(error) {
  if (error?.response?.status === 429) {
    const retry = Number(error.response.headers?.['retry-after'] || error.response.data?.detail?.retry_after)
    return Number.isFinite(retry) && retry > 0
      ? `ContextIQ is handling several requests. Your saved data is unchanged; try again in ${Math.ceil(retry)} seconds.`
      : 'ContextIQ is handling several requests. Your saved data is unchanged; please try again shortly.'
  }
  const detail = error?.response?.data?.detail
  if (detail && typeof detail === 'object') {
    if (typeof detail.message === 'string' && detail.message.trim()) return detail.message
    if (typeof detail.msg === 'string' && detail.msg.trim()) return detail.msg
  }
  if (error?.response?.status >= 500) return 'The server could not complete this request. Please retry.'
  if (typeof detail === 'string' && detail.trim()) return detail

  if (Array.isArray(detail)) {
    const messages = detail.map(item => {
      const message = typeof item?.msg === 'string' ? item.msg : ''
      const location = Array.isArray(item?.loc)
        ? item.loc.filter(part => typeof part === 'string' || typeof part === 'number').join('.')
        : ''
      return message ? (location ? `${location}: ${message}` : message) : ''
    }).filter(Boolean)
    if (messages.length) return messages.join('; ')
  }

  if (error?.code === 'ERR_CANCELED') return 'This request was cancelled.'
  if (error?.code === 'ECONNABORTED' || error?.code === 'ETIMEDOUT') return 'The backend request timed out. Please retry.'
  if (error?.request && !error?.response) return 'ContextIQ backend is currently unavailable.'
  return typeof error?.message === 'string' && error.message.trim()
    ? error.message
    : 'The request could not be completed.'
}

export function requireItems(response, label) {
  if (!response || !Array.isArray(response.items)) {
    throw new Error(`The ${label} response was incomplete. Refresh the page and try again.`)
  }
  return response.items
}
