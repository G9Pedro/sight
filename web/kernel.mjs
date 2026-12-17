import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

export const read = name => readFileSync(new URL(name, import.meta.url))
export const fixture = name => JSON.parse(read(name + '.json'))
export async function kernel(bytes) {
  const send = await transport(bytes)
  return (command, input) => send(JSON.stringify({ command, input }))
}

export async function transport(bytes = read('sight_kernel.wasm')) {
  const { instance: { exports: k } } = await WebAssembly.instantiate(bytes)
  return raw => {
    const data = Buffer.from(raw)
    const ptr = k.reserve(data.length)
    assert(ptr, 'Input exceeds the 8 MiB worker limit')
    new Uint8Array(k.memory.buffer, ptr, data.length).set(data)
    const out = k.execute()
    return JSON.parse(Buffer.from(k.memory.buffer, out, k.result_len()))
  }
}
