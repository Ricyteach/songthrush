// The files of the voice: listed in index.json, in parts that are named by their content, and kept in the browser.
// A part that is kept is therefore always the right one, and an interrupted download goes on where it stopped.
const wait = ms => new Promise(r => setTimeout(r, ms));
export class Files {
  constructor(base, name = 'songthrush') { this.base = base; this.name = name; this.log = () => { }; }
  async open() { try { this.cache = this.name ? await caches.open(this.name) : null; } catch { this.cache = null; } const u = this.base + 'index.json', c = this.cache; try { const r = await fetch(u, { cache: 'no-cache' }); if (!r.ok) { const e = new Error('index.json: status ' + r.status); e.gone = r.status === 404; throw e; } const t = await r.text(); this.index = JSON.parse(t); try { await c?.put(u, new Response(t)); await this.tidy(); } catch { } } catch (e) { const r = !e.gone && await c?.match(u); if (!r) throw e; this.index = await r.json(); } return this.index; }
  // Parts of an older version are removed. Only names inside the voice's own folder are looked at.
  async tidy() { const keep = new Set(Object.values(this.index.files).flat().map(p => this.base + p.f)); for (const q of await this.cache.keys()) if (q.url.startsWith(this.base) && q.url !== this.base + 'index.json' && !keep.has(q.url)) await this.cache.delete(q); }
  size(names) { return names.flatMap(f => this.index.files[f] || []).reduce((a, p) => a + p.n, 0); }
  async part(p, on) {
    const u = this.base + p.f, c0 = this.cache; try { const h = c0 && await c0.match(u); if (h) { const b = new Uint8Array(await h.arrayBuffer()); if (b.length === p.n) { on?.(p.n); return b; } await c0.delete(u); } } catch { }
    for (let i = 0; ; i++) { let got = 0, t; const c = new AbortController(), alive = () => { clearTimeout(t); t = setTimeout(() => c.abort(), 25000); }; alive();
      try { const r = await fetch(u, { signal: c.signal }); if (!r.ok) { const e = new Error(p.f + ': status ' + r.status); e.gone = r.status === 404; throw e; } const R = r.body.getReader(), b = new Uint8Array(p.n); for (;;) { const { done, value } = await R.read(); if (done) break; alive(); if (got + value.length > p.n) throw new Error(p.f + ': wrong size'); b.set(value, got); got += value.length; on?.(value.length); } clearTimeout(t); if (got !== p.n) throw new Error(p.f + ': not complete'); try { await c0?.put(u, new Response(b)); this.kept?.(p.f, p.n); } catch (e) { this.log('not kept: ' + e.name); } return b;
      } catch (e) { clearTimeout(t); on?.(-got); if (e.gone || i >= 5) throw e; await wait(1500 * 2 ** i); } } }
  async get(name, on) { const L = this.index.files[name]; if (!L) throw new Error('no file named ' + name); if (L.length === 1) return this.part(L[0], on); const o = new Uint8Array(L.reduce((a, p) => a + p.n, 0)); let at = 0; for (const p of L) { o.set(await this.part(p, on), at); at += p.n; } return o; }
}
export const unzip = async b => new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).text();
