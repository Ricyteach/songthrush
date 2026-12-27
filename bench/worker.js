// One model in a worker. {t:'init', spec} then {t:'say', ids, style}
import { Core, lengths, frames } from '/src/core.js';
let run; const get = async u => new Uint8Array(await (await fetch(u)).arrayBuffer());
onmessage = async ({ data: m }) => { try {
  if (m.t === 'init') { const s = m.spec, t0 = performance.now(); let load;
    if (s.kind === 'ours') { const [w, j, b] = await Promise.all([get(`/dist/engine.${s.simd || 'relaxed'}.wasm`), fetch(s.model + '.json').then(r => r.json()), get(s.model + '.bin')]); load = performance.now(); const c = await Core.create(w, j, b); if (s.fine) { c.addFine(await fetch(s.fine + '.json').then(r => r.json()), await get(s.fine + '.bin')); c.sound = c.fine; } run = async (ids, st) => { const raw = c.text(ids, st); c.melody(frames(lengths(raw))); return c.sound(); }; }
    else { const ort = await import('/lab/www/ort.wasm.min.mjs'); ort.env.wasm.numThreads = s.threads || 1; ort.env.wasm.wasmPaths = '/lab/www/'; ort.env.logLevel = 'error'; const b = await get(s.model); load = performance.now(); const S = await ort.InferenceSession.create(b, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }); const I = S.inputNames;
      run = async (ids, st) => { const f = {}; f[I[0]] = new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]); f.style = new ort.Tensor('float32', st, [1, 256]); f.speed = new ort.Tensor('float32', Float32Array.of(1), [1]); const o = await S.run(f); return o[S.outputNames[0]].data; }; }
    postMessage({ t: 'ready', load: performance.now() - load, net: load - t0 }); }
  else { const t0 = performance.now(), x = await run(m.ids, m.style); postMessage({ t: 'done', ms: performance.now() - t0, n: x.length, pcm: m.keep ? Float32Array.from(x) : null }); }
} catch (e) { postMessage({ t: 'error', why: String(e && e.message || e) }); } };
