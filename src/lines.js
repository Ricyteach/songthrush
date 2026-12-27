// Finished lines, kept in the browser as 16-bit samples, so that a line that was made once is there at once the next time.
const hash = s => { let a = 0x811c9dc5, b = 5381; for (let i = 0; i < s.length; i++) { const c = s.charCodeAt(i); a = Math.imul(a ^ c, 16777619) >>> 0; b = (Math.imul(b, 33) ^ c) >>> 0; } return a.toString(36) + '-' + b.toString(36); };
const AT = 'https://songthrush.invalid/line/';
export class Lines {
  constructor(limit = 120e6) { this.limit = limit; this.used = null; this.ready = (async () => { try { this.c = await caches.open('songthrush-lines'); let n = 0; for (const q of await this.c.keys()) n += +(new URL(q.url).searchParams.get('n')) || 0; this.used = n; this.by = new Map((await this.c.keys()).map(q => { const u = new URL(q.url); return [u.pathname.split('/').pop(), q.url]; })); } catch { this.c = null; this.by = new Map(); } })(); }
  key(o) { return hash(JSON.stringify(o)); }
  async get(k) { await this.ready; const u = this.by.get(k); if (!u) return null; try { const r = await this.c.match(u); if (!r) { this.by.delete(k); return null; } const q = new Int16Array(await r.arrayBuffer()), o = new Float32Array(q.length); for (let i = 0; i < q.length; i++) o[i] = q[i] / 32767; return o; } catch { return null; } }
  async put(k, x) { await this.ready; if (!this.c) return false; const q = new Int16Array(x.length); for (let i = 0; i < x.length; i++) q[i] = Math.max(-32768, Math.min(32767, Math.round(x[i] * 32767))); const n = q.byteLength, u = `${AT}${k}?n=${n}`; try { while (this.used + n > this.limit && this.by.size) await this.drop(this.by.keys().next().value); if (this.by.has(k)) await this.drop(k); await this.c.put(u, new Response(q)); this.by.set(k, u); this.used += n; return true; } catch { return false; } }
  async drop(k) { const u = this.by.get(k); this.by.delete(k); if (u) { this.used -= +(new URL(u).searchParams.get('n')) || 0; try { await this.c.delete(u); } catch { } } }
  async clear() { await this.ready; try { await caches.delete('songthrush-lines'); this.c = await caches.open('songthrush-lines'); } catch { } this.by.clear(); this.used = 0; }
}
