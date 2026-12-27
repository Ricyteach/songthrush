// The engine and its weights. One Core speaks one line at a time.
export class Core {
  static async create(wasm, man, bin) { const m = await WebAssembly.instantiate(wasm, {}); return new Core((m.instance || m).exports, man, bin); }
  constructor(e, man, bin) { this.e = e; this.add(man, bin); }
  // The finer sound stage can be added later, between two lines.
  addFine(man, bin) { this.e.more(); this.e.fine_from_here(); this.add(man, bin); this.hasFine = true; }
  fine() { const n = this.e.fine(); if (n < 0) throw new Error('not enough memory'); return this.f(this.e.p_audio(), n).slice(); }
  add(man, bin) { const e = this.e; let at = 0; const u = new Uint8Array(bin.buffer || bin, bin.byteOffset || 0, bin.byteLength);
    const size = it => it[0] === 'v' ? it[1] * 4 : it[0] === 'h' ? 4 + 2 * it[1] : it[0] === 'p' ? it[4] : it[2] * 8 + it[1] * it[2], p = e.staging(Math.max(...man.items.map(size)));
    for (const it of man.items) { const n = size(it); new Uint8Array(e.memory.buffer, p, n).set(u.subarray(at, at + n)); at += n; if ((it[0] === 'v' ? e.add_vec(it[1]) : it[0] === 'h' ? e.add_half(it[1]) : it[0] === 'p' ? e.add_packed(it[1], it[2]) : e.add_lin(it[1], it[2])) < 0) throw new Error('not enough memory'); } e.done(); }
  f(p, n) { return new Float32Array(this.e.memory.buffer, p, n); }
  text(ids, style) { const e = this.e; this.f(e.p_ids(), 512).set(ids); this.f(e.p_style(), 256).set(style); if (e.text(ids.length) < 0) throw new Error('not enough memory'); return this.f(e.p_raw(), ids.length).slice(); }
  melody(map) { const e = this.e; this.n = map.length * 600; new Int32Array(e.memory.buffer, e.p_map(), map.length).set(map); if (e.melody(map.length) < 0) throw new Error('not enough memory'); return { f0: this.f(e.p_f0(), 2 * map.length), energy: this.f(e.p_energy(), 2 * map.length) }; }
  // The sound in pieces. With quick = 0 the pieces give exactly the same samples as the whole. With quick > 0 (frames of 10.7 ms)
  // the first piece is made from that many frames alone, before the rest of the line, so that a long line starts sooner.
  *stream(quick = 0, first = 72, next = 160, time) {
    const e = this.e, now = () => performance.now(), all = this.n, ok = n => { if (n < 0) throw new Error('not enough memory'); return n; }, M = ok(e.prepare()); let at = 0, t = now(); const head = (a, b) => { t = now(); ok(e.head(a, b)); time?.('head', now() - t, b); }, voice = n => { t = now(); const to = ok(e.sound(n)); time?.('voice', now() - t, Math.min(n + 27, M)); const x = to > at ? this.f(e.p_audio() + at * 4, to - at).slice() : null; at = Math.max(at, to); return x; };
    if (quick && M > quick * 1.5) { head(0, quick); const n = Math.min(first, quick - 51), x = voice(n); if (x) yield x; const m = quick - 51 - n, y = m > 20 ? voice(m) : null; if (y) yield y; head(m > 20 ? n + m : n, M); first = next; } else head(0, M);
    for (let n = first; ; n = next) { const x = voice(n); if (x) yield x; if (at >= all) return; } }
  sound() { const L = [...this.stream(0, 1e5)]; return L[0]; }
}
export const lengths = (raw, speed = 1) => Array.from(raw, r => Math.max(1, Math.round(r / speed)));
export const frames = dur => { const o = []; dur.forEach((d, i) => { for (let k = 0; k < d; k++) o.push(i); }); return o; };
