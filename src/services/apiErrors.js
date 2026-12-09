export function apiErrorMessage(error) {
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
