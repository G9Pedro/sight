import assert from 'node:assert/strict'
import { kernel, fixture } from './kernel.mjs'

const run = await kernel()
const { scene } = fixture('prove')
const truth = Math.hypot(2.2, 2.4, 0.8)
const trials = 128
let seed = 123456789
const uniform = () => ((seed = (1664525 * seed + 1013904223) >>> 0) + 0.5) / 2 ** 32
const normal = () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform())
const results = [[0, undefined], [0.01, undefined], [0.01, 0.01], [-0.01, 0.01]]
  .map(([bias, scaleBiasBound]) => ({ bias, scaleBiasBound, solved: 0, covered: 0, absolute: 0 }))
for (let i = 0; i < trials; i++) {
  const noisy = structuredClone(scene)
  for (const point of Object.values(noisy.points)) {
    for (const pixel of Object.values(point)) {
      pixel[0] += noisy.clickPx * normal()
      pixel[1] += noisy.clickPx * normal()
    }
  }
  const reference = noisy.rects[0]
  for (const dim of ['width', 'height']) reference[dim] += reference.sigma * normal()
  for (const row of results) {
    const sample = structuredClone(noisy)
    for (const dim of ['width', 'height']) sample.rects[0][dim] += scene.rects[0][dim] * row.bias
    const result = run('prove', {scene: sample, scaleBiasBound: row.scaleBiasBound})
    assert(!result.error, result.error)
    if (result.status === 'unavailable') continue
    const {value, interval: [low, high]} = result.measurements[0]
    const miss = Math.abs(value - truth)
    row.solved++
    row.covered += Number(low <= truth && truth <= high)
    row.absolute += miss
  }
}
for (const {bias, scaleBiasBound, solved, covered, absolute} of results) {
  console.log({ trials, bias, scaleBiasBound, solved, covered, unavailable: trials - solved, maeMm: absolute * 1000 / solved })
  assert(solved >= 0.9 * trials)
  assert(bias === 0 || scaleBiasBound ? covered >= 0.85 * solved : covered <= 0.25 * solved)
}
