import test from 'node:test'
import assert from 'node:assert/strict'
import { clampTrendCount, trendControlLimits } from '../../src/services/trendConstraints.js'

for (const [count, topics, clusters, topicMax, clusterMax] of [
  [0, false, false, 0, 0],
  [1, false, false, 1, 0],
  [2, true, false, 2, 1],
  [10, true, true, 10, 9],
]) {
  test(`limits topic and cluster controls for ${count} selected papers`, () => {
    assert.deepEqual(trendControlLimits(count), {
      selectedPaperCount: count,
      canSetTopicsManually: topics,
      maximumTopicCount: topicMax,
      canSetClustersManually: clusters,
      maximumClusterCount: clusterMax,
    })
  })
}

test('clamps persisted manual counts into the current valid selection range', () => {
  assert.equal(clampTrendCount('5', 2, 2), 2)
  assert.equal(clampTrendCount('3', 2, 9), 3)
  assert.equal(clampTrendCount('invalid', 2, 9), 2)
})
