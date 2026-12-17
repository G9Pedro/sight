// Produce a portable, offline page. No server, bundler or browser plugins.
import { readFileSync, writeFileSync } from 'node:fs'
import {kernel} from './kernel.mjs'
const read = name => readFileSync(new URL(name, import.meta.url), 'utf8')
const bytes = readFileSync(process.argv[2] || 'wasm/target/wasm32-unknown-unknown/release/sight_kernel.wasm')
const fixtures = Object.fromEntries(['prove','capture','motion'].map(k=>[k,JSON.parse(read(k+'.json'))]))
// The initial view is a real result from this exact binary. Edited inputs
// always go through the worker, and never reuse an example response.
const run = await kernel(bytes)
const initial = Object.fromEntries(Object.entries(fixtures).map(([command,input]) => {
  const result = run(command, input)
  if (result.error || result.status === 'unavailable') throw Error(JSON.stringify(result))
  return [command, result]
}))
const html = read('index.html')
  .replace('/*WORKER*/', () => read('worker.js'))
  .replace('__WASM__', bytes.toString('base64'))
  .replace('__INPUTS__', () => JSON.stringify({fixtures, initial}).replaceAll('<','\\u003c'))
writeFileSync(new URL('sight.html',import.meta.url),html)
