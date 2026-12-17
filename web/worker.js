const ready = WebAssembly.instantiate(Uint8Array.from(atob('__WASM__'), c => c.charCodeAt(0)))
onmessage = async ({data}) => {
  try {
    const {instance:{exports:k}} = await ready
    const buf = new TextEncoder().encode(JSON.stringify(data))
    const ptr = k.reserve(buf.length)
    if (!ptr) throw Error('Request exceeds the 8 MiB worker limit')
    new Uint8Array(k.memory.buffer,ptr,buf.length).set(buf)
    const start = performance.now()
    const out = k.execute()
    const text = new TextDecoder().decode(new Uint8Array(k.memory.buffer,out,k.result_len()))
    postMessage({result:JSON.parse(text),ms:performance.now()-start})
  } catch (e) {
    postMessage({result:{error:e.message}})
  }
}
