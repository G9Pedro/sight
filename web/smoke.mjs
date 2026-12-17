import assert from 'node:assert/strict'
import { kernel, fixture, transport } from './kernel.mjs'

const run = await kernel()
const input = fixture('prove')
const send = await transport()
for (const raw of ['null', '42', '[]', '{}', '{"input":{}}', '{"command":"prove"}', '{']) {
  assert.equal(send(raw).status, 'unavailable', raw)
}
const proof = run('prove', input)
assert.deepEqual(send(JSON.stringify({ command: 'prove', input })), proof)
assert.equal(proof.status, 'conditional')
assert.equal(proof.measurements[0].decision, 'indeterminate')
assert.equal(proof.witnesses[0].status, 'rejected')
assert.equal(proof.witnesses[0].weight, 0)
assert.deepEqual(run('prove', input), proof)
delete input.scene.views.a.k1
assert.equal(run('prove', input).status, 'unavailable')
assert.equal(run('prove', null).status, 'unavailable')
const plan = run('capture', fixture('capture'))
assert(plan.ok && plan.predicted2SigmaM > 0 && plan.predicted2SigmaM < plan.repeat2SigmaM)
const motion = run('motion', fixture('motion'))
const speed = motion.tracks[0].segments[0].speedMps
assert(Math.abs(speed - 0.5) < 1e-9)
console.log({ measurement: proof.measurements[0], rejected: proof.witnesses[0].mahalanobis,
  predicted2SigmaM: plan.predicted2SigmaM, speed })
