export function trendControlLimits(selectedPaperCount) {
  const count = Math.max(0, Math.trunc(Number(selectedPaperCount) || 0))
  return {
    selectedPaperCount: count,
    canSetTopicsManually: count >= 2,
    maximumTopicCount: Math.min(12, count),
    canSetClustersManually: count >= 3,
    maximumClusterCount: Math.max(0, Math.min(10, count - 1)),
  }
}

export function clampTrendCount(value, minimum, maximum) {
  const numericValue = Number(value)
  return Math.max(minimum, Math.min(maximum, Number.isFinite(numericValue) ? Math.trunc(numericValue) : minimum))
}
