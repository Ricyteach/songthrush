// How a line is delivered. The engine first plans the length of every sound, then pitch and energy. Between those steps
// this file changes the plan, so feeling is made in the speech itself and not by stretching the finished sound.
export const PLAIN = { pace: 1, pitch: 0, range: 1, energy: 0, whisper: 0, size: 1 };
export const FEELINGS = {
  joyful: { pace: 1.06, pitch: 1.6, range: 1.3, energy: .25 }, angry: { pace: 1.06, pitch: .8, range: 1.35, energy: .6 }, sad: { pace: .87, pitch: -1.2, range: .7, energy: -.35 },
  afraid: { pace: 1.1, pitch: 1.8, range: 1.1, energy: -.1 }, surprised: { pace: 1.03, pitch: 2, range: 1.5, energy: .3 }, tender: { pace: .92, pitch: .3, range: .85, energy: -.4 },
  stern: { pace: .95, pitch: -.8, range: .85, energy: .3 }, sleepy: { pace: .82, pitch: -1.2, range: .6, energy: -.5 }, bored: { pace: .92, pitch: -.6, range: .5, energy: -.15 },
  shout: { pace: .97, pitch: 3.5, range: 1.35, energy: 1.1 }, whisper: { pace: .92, whisper: 1, energy: -.2 } };
export const blend = (a, b, k = 1) => { const o = {}; for (const n in PLAIN) { const x = a?.[n] ?? PLAIN[n], y = b?.[n] ?? PLAIN[n], one = n === 'pace' || n === 'range' || n === 'size'; o[n] = one ? x * y ** k : x + y * k; } return o; };
// raw: planned length of every symbol. strong: a set of symbol positions to stress (or null)
export function timing(raw, d, strong) { const o = new Array(raw.length); let over = 0; for (let i = 0; i < raw.length; i++) { const w = raw[i] / d.pace * (strong?.has(i) ? 1.18 : 1), r = Math.max(1, Math.round(w)); over += r - w; o[i] = r; } return o; }
export function melody(f0, en, map, d, strong) {
  let s = 0, n = 0; for (const f of f0) if (f > 40) { s += Math.log2(f); n++; } if (!n) return; const mid = s / n, up = d.pitch / 12;
  for (let i = 0; i < f0.length; i++) { const k = strong?.has(map[i >> 1]) ? 1 : 0; if (d.whisper >= .5) f0[i] = 0; else if (f0[i] > 40) f0[i] = Math.min(700, 2 ** (mid + (Math.log2(f0[i]) - mid) * d.range + up + k * .17)); if (en[i] > .3) en[i] += d.energy + k * .5; }
}
