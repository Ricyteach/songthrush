// Songthrush: a small speech engine for WebAssembly. No outside library and no operating system.
// Weights are whole numbers from -63 to 63, stored 64 higher; each input row is scaled to -128..127 as it arrives. The products use the
// relaxed dot product, which Chrome turns into one processor instruction where the processor has it.
#include <wasm_simd128.h>
#include <stdint.h>
#define EX(n) __attribute__((export_name(#n)))
#define A16 __attribute__((aligned(16)))
typedef v128_t V; typedef float f32;
#define LD wasm_v128_load
#define ST wasm_v128_store
#define SP wasm_f32x4_splat
#define ADD wasm_f32x4_add
#define SUB wasm_f32x4_sub
#define MUL wasm_f32x4_mul
#ifdef __wasm_relaxed_simd__
#define FMA(a,b,c) wasm_f32x4_relaxed_madd(a,b,c)
#define DOT(w,x,a) wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x,w,a)
#define RND(x) wasm_i32x4_relaxed_trunc_f32x4(wasm_f32x4_nearest(x))
#else
#define FMA(a,b,c) ADD(MUL(a,b),c)
static inline V DOT(V w, V x, V a) { V l = wasm_i16x8_extmul_low_i8x16(w, x), h = wasm_i16x8_extmul_high_i8x16(w, x); V p = wasm_i32x4_extadd_pairwise_i16x8(l), q = wasm_i32x4_extadd_pairwise_i16x8(h); return wasm_i32x4_add(a, wasm_i32x4_add(wasm_i32x4_shuffle(p, q, 0, 2, 4, 6), wasm_i32x4_shuffle(p, q, 1, 3, 5, 7))); }
#define RND(x) wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(x))
#endif
void *memcpy(void *d, const void *s, unsigned long n) { return __builtin_memcpy(d, s, n); }
void *memset(void *d, int c, unsigned long n) { return __builtin_memset(d, c, n); }

// ---- memory: weights first and for good, then working space that starts again with every line
extern unsigned char __heap_base; static uint32_t top, keep; static int failed;
static void *get(uint32_t n) { if (!top) top = ((uint32_t)&__heap_base + 63) & ~63u; uint32_t p = top; top = (top + n + 63) & ~63u; uint32_t have = __builtin_wasm_memory_size(0) << 16; if (top + 65536 > have && __builtin_wasm_memory_grow(0, ((top + 65536 - have) >> 16) + 16) == (unsigned long)-1) failed = 1; return (void *)p; }
#define F(n) ((f32 *)get((n) * 4u))

typedef struct { int in, out, in4; int8_t *w; f32 *s, *b, *ws, *is; } Lin; // is: a factor for every input, so that a few large ones do not coarsen the rest
static Lin L[512]; static f32 *Vc[512]; static int nl, nv, li, vi;
static uint8_t *stage; static uint32_t stagen;
EX(staging) void *staging(uint32_t n) { if (n > stagen) { stage = get(n); stagen = n; } return stage; }
// in, out, then in the staging area: scales [out], offsets [out], weights [out][in]
EX(add_lin) int add_lin(int in, int out) {
  Lin *l = &L[nl++]; l->is = 0; int o8 = (out + 7) & ~7, i4 = (in + 3) & ~3; l->in = in; l->out = out; l->in4 = i4; l->s = F(o8); l->b = F(o8); l->ws = F(o8); l->w = get(o8 * i4);
  const f32 *s = (f32 *)stage; const int8_t *w = (int8_t *)(s + 2 * out); memset(l->w, 64, o8 * i4); memset(l->s, 0, o8 * 4); memset(l->b, 0, o8 * 4); memset(l->ws, 0, o8 * 4);
  for (int o = 0; o < out; o++) { l->s[o] = s[o]; l->b[o] = s[out + o]; int sum = 0; int8_t *p = l->w + (o & ~7) * i4 + (o & 7) * 4; const int8_t *r = w + (uint32_t)o * in; for (int i = 0; i < in; i++) { p[(i >> 2) * 32 + (i & 3)] = r[i] + 64; sum += r[i]; } l->ws[o] = sum; }
  return failed ? -1 : nl; }
// The same layer, packed: base and 16-bit values for scales and offsets, then the counts of every weight value and the
// weights in four mixed streams of range asymmetric numeral coding (14-bit counts, 32-bit states, 16-bit words).
static f32 half(uint32_t h) { uint32_t e = (h >> 10) & 31, m = h & 1023; union { uint32_t i; f32 f; } u; if (!e) { f32 v = m * 5.9604645e-8f; return h & 32768 ? -v : v; } u.i = ((h & 32768) << 16) | ((e + 112) << 23) | (m << 13); return u.f; }
static const uint8_t *halves(const uint8_t *p, int n, f32 *d) { f32 k; memcpy(&k, p, 4); p += 4; const uint16_t *h = (const uint16_t *)p; for (int i = 0; i < n; i++) d[i] = half(h[i]) * k; return p + 2 * n; }
static uint8_t slot[16384];
EX(add_packed) int add_packed(int in, int out) {
  Lin *l = &L[nl++]; int o8 = (out + 7) & ~7, i4 = (in + 3) & ~3; l->in = in; l->out = out; l->in4 = i4; l->s = F(o8); l->b = F(o8); l->ws = F(o8); l->w = get(o8 * i4); if (failed) return -1; memset(l->w, 64, o8 * i4); memset(l->s, 0, o8 * 4); memset(l->b, 0, o8 * 4); memset(l->ws, 0, o8 * 4);
  l->is = F(i4); const uint8_t *p = halves(halves(halves(stage, in, l->is), out, l->s), out, l->b); const uint16_t *fr = (const uint16_t *)p; uint32_t cum[256], c = 0, f[256]; for (int i = 0; i < 256; i++) { f[i] = fr[i]; cum[i] = c; for (uint32_t j = 0; j < f[i] && c < 16384; j++) slot[c++] = i; } p += 512; uint32_t x[4]; memcpy(x, p, 16); const uint16_t *r = (const uint16_t *)(p + 16); int k = 0;
  for (int o = 0; o < out; o++) { int8_t *w = l->w + (o & ~7) * i4 + (o & 7) * 4; int sum = 0; for (int i = 0; i < in; i++, k = (k + 1) & 3) { uint32_t v = x[k], m = v & 16383, s = slot[m]; v = f[s] * (v >> 14) + m - cum[s]; if (v < 65536) v = (v << 16) | *r++; x[k] = v; int q = (int)s - 128; w[(i >> 2) * 32 + (i & 3)] = q + 64; sum += q; } l->ws[o] = sum; }
  return nl; }
EX(add_half) int add_half(int n) { f32 *v = F(n + 8); if (failed) return -1; halves(stage, n, v); Vc[nv++] = v; return nv; }
EX(add_vec) int add_vec(int n) { f32 *v = F(n + 8); memcpy(v, stage, n * 4); Vc[nv++] = v; return failed ? -1 : nv; }
EX(done) uint32_t done(void) { keep = top; return keep; }
// Before weights are added later, between two lines
EX(more) void more(void) { top = keep; }

// ---- products
static uint8_t *Q; static uint32_t Qn; // rows as small whole numbers
static void quant(const f32 *x0, const f32 *is, int n, uint8_t *u, f32 *s, f32 *z, int *sum) { int8_t *q = (int8_t *)u; const f32 *x = x0; if (is) { static f32 y[3616] A16; for (int j = 0; j < n; j += 4) ST(y + j, MUL(LD(x0 + j), LD(is + j))); x = y; }
  V a = SP(0), b = a; int i = 0; for (; i + 4 <= n; i += 4) { V v = LD(x + i); a = wasm_f32x4_pmin(a, v); b = wasm_f32x4_pmax(b, v); }
  A16 f32 m[8]; ST(m, a); ST(m + 4, b); f32 lo = 0, hi = 0; for (int k = 0; k < 4; k++) { if (m[k] < lo) lo = m[k]; if (m[4 + k] > hi) hi = m[4 + k]; } for (; i < n; i++) { if (x[i] < lo) lo = x[i]; if (x[i] > hi) hi = x[i]; }
  f32 d = (hi - lo) / 255.f; if (d < 1e-12f) d = 1e-12f; f32 zp = __builtin_rintf(-lo / d) - 128.f; *s = d; *z = zp; V r = SP(1.f / d), o = SP(zp), t = wasm_i32x4_splat(0);
  for (i = 0; i + 16 <= n; i += 16) { V c[4]; for (int k = 0; k < 4; k++) c[k] = RND(FMA(LD(x + i + 4 * k), r, o)); V v = wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(c[0], c[1]), wasm_i16x8_narrow_i32x4(c[2], c[3])); t = wasm_i32x4_add(t, wasm_i32x4_extadd_pairwise_i16x8(wasm_i16x8_extadd_pairwise_i8x16(v))); ST(q + i, v); }
  int S = wasm_i32x4_extract_lane(t, 0) + wasm_i32x4_extract_lane(t, 1) + wasm_i32x4_extract_lane(t, 2) + wasm_i32x4_extract_lane(t, 3); for (; i < n; i++) { f32 v = __builtin_rintf(x[i] / d + zp); q[i] = v < -128 ? -128 : v > 127 ? 127 : (int8_t)v; S += q[i]; } for (; i & 3; i++) q[i] = 0; *sum = S * 64; }
#define SPL(p) wasm_v128_load32_splat(p)
static void lin(const Lin *l, const f32 *x, int T, int xs, f32 *y, int ys) { // y[t] = W x[t] + b
  int in = l->in, i4 = l->in4, G = i4 >> 2; A16 f32 S[32], Z[32]; int U[32];
  for (int t0 = 0; t0 < T; t0 += 32) {
    int n = T - t0 < 32 ? T - t0 : 32; for (int t = 0; t < n; t++) quant(x + (t0 + t) * xs, l->is, in, Q + t * i4, S + t, Z + t, U + t);
    for (int o = 0; o < l->out; o += 8) {
      const int8_t *W = l->w + o * i4; V s0 = LD(l->s + o), s1 = LD(l->s + o + 4), b0 = LD(l->b + o), b1 = LD(l->b + o + 4), w0 = LD(l->ws + o), w1 = LD(l->ws + o + 4); int left = l->out - o;
#define OUT(k, a, b) { V s = SP(S[t + k]), z = SP(-Z[t + k]), u = wasm_i32x4_splat(U[t + k]); V r0 = FMA(MUL(FMA(z, w0, wasm_f32x4_convert_i32x4(wasm_i32x4_sub(a, u))), s), s0, b0), r1 = FMA(MUL(FMA(z, w1, wasm_f32x4_convert_i32x4(wasm_i32x4_sub(b, u))), s), s1, b1); f32 *d = y + (t0 + t + k) * ys + o; if (left >= 8) { ST(d, r0); ST(d + 4, r1); } else { A16 f32 m[8]; ST(m, r0); ST(m + 4, r1); for (int j = 0; j < left; j++) d[j] = m[j]; } }
      int t = 0; for (; t + 4 <= n; t += 4) {
        const uint8_t *q0 = Q + t * i4, *q1 = q0 + i4, *q2 = q1 + i4, *q3 = q2 + i4; const int8_t *w = W; V a0 = wasm_i32x4_splat(0), a1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0, e0 = a0, e1 = a0;
        for (int g = 0; g < G; g++, w += 32) { V u = LD(w), v = LD(w + 16), p = SPL(q0 + 4 * g); a0 = DOT(u, p, a0); a1 = DOT(v, p, a1); p = SPL(q1 + 4 * g); c0 = DOT(u, p, c0); c1 = DOT(v, p, c1); p = SPL(q2 + 4 * g); d0 = DOT(u, p, d0); d1 = DOT(v, p, d1); p = SPL(q3 + 4 * g); e0 = DOT(u, p, e0); e1 = DOT(v, p, e1); }
        OUT(0, a0, a1) OUT(1, c0, c1) OUT(2, d0, d1) OUT(3, e0, e1) }
      for (; t < n; t++) { const uint8_t *q0 = Q + t * i4; const int8_t *w = W; V a0 = wasm_i32x4_splat(0), a1 = a0, c0 = a0, c1 = a0; int g = 0; for (; g + 2 <= G; g += 2, w += 64) { V p = SPL(q0 + 4 * g), r = SPL(q0 + 4 * g + 4); a0 = DOT(LD(w), p, a0); a1 = DOT(LD(w + 16), p, a1); c0 = DOT(LD(w + 32), r, c0); c1 = DOT(LD(w + 48), r, c1); } if (g < G) { V p = SPL(q0 + 4 * g); a0 = DOT(LD(w), p, a0); a1 = DOT(LD(w + 16), p, a1); } a0 = wasm_i32x4_add(a0, c0); a1 = wasm_i32x4_add(a1, c1); OUT(0, a0, a1) }
    } } }
// a convolution over time, k frames wide: k neighboring rows side by side, then a product
static void conv(const Lin *l, const f32 *x, int T, int C, int k, f32 *y, int ys) { static f32 *u; static int un; int n = k * C; if (un < n * 32) { un = n * 32; } u = F(n * 32); int h = k / 2; for (int t0 = 0; t0 < T; t0 += 32) { int m = T - t0 < 32 ? T - t0 : 32; for (int t = 0; t < m; t++) for (int j = 0; j < k; j++) { int s = t0 + t + j - h; f32 *d = u + t * n + j * C; if (s < 0 || s >= T) memset(d, 0, C * 4); else memcpy(d, x + s * C, C * 4); } lin(l, u, m, n, y + t0 * ys, ys); } }

// ---- functions, four values at a time
static inline V vexp(V x) { x = wasm_f32x4_pmax(wasm_f32x4_pmin(x, SP(88.f)), SP(-87.f)); V n = wasm_f32x4_nearest(MUL(x, SP(1.44269504f))); x = FMA(n, SP(-0.693145752f), x); x = FMA(n, SP(-1.42860677e-6f), x); V p = SP(1.9875691e-4f); p = FMA(p, x, SP(1.3981999e-3f)); p = FMA(p, x, SP(8.3334519e-3f)); p = FMA(p, x, SP(4.1665796e-2f)); p = FMA(p, x, SP(1.6666666e-1f)); p = FMA(p, x, SP(.5f)); p = FMA(p, x, SP(1.f)); p = FMA(p, x, SP(1.f)); return wasm_i32x4_add(p, wasm_i32x4_shl(wasm_i32x4_trunc_sat_f32x4(n), 23)); }
static inline V vsig(V x) { return wasm_f32x4_div(SP(1), ADD(SP(1), vexp(wasm_f32x4_neg(x)))); }
static inline V vtanh(V x) { return SUB(MUL(SP(2), vsig(ADD(x, x))), SP(1)); }
static inline V vgelu(V x) { V a = MUL(wasm_f32x4_abs(x), SP(.70710678f)), t = wasm_f32x4_div(SP(1), FMA(a, SP(.3275911f), SP(1))); V p = SP(1.061405429f); p = FMA(p, t, SP(-1.453152027f)); p = FMA(p, t, SP(1.421413741f)); p = FMA(p, t, SP(-.284496736f)); p = FMA(p, t, SP(.254829592f)); p = MUL(MUL(p, t), vexp(wasm_f32x4_neg(MUL(a, a)))); V e = SUB(SP(1), p); e = wasm_v128_or(e, wasm_v128_and(x, SP(-0.f))); return MUL(MUL(x, SP(.5f)), ADD(SP(1), e)); }
static inline V vgelun(V x) { V c = MUL(x, MUL(FMA(MUL(x, x), SP(.044715f), SP(1)), SP(.79788456f))); return MUL(MUL(x, SP(.5f)), ADD(SP(1), vtanh(c))); }
static void norm(const f32 *x, int n, f32 eps, const f32 *g, const f32 *b, f32 *y) { V s = SP(0); for (int i = 0; i < n; i += 4) s = ADD(s, LD(x + i)); A16 f32 m[4]; ST(m, s); f32 mu = (m[0] + m[1] + m[2] + m[3]) / n; V u = SP(mu); s = SP(0); for (int i = 0; i < n; i += 4) { V d = SUB(LD(x + i), u); s = FMA(d, d, s); } ST(m, s); V r = SP(1.f / __builtin_sqrtf((m[0] + m[1] + m[2] + m[3]) / n + eps)); for (int i = 0; i < n; i += 4) { V v = MUL(SUB(LD(x + i), u), r); ST(y + i, g ? FMA(v, LD(g + i), LD(b + i)) : v); } }
static void lrelu(f32 *x, int n) { V z = SP(0), a = SP(.2f); for (int i = 0; i < n; i += 4) { V v = LD(x + i); ST(x + i, wasm_v128_bitselect(MUL(v, a), v, wasm_f32x4_lt(v, z))); } }

// ---- layers
#define NL (&L[li++])
#define NV (Vc[vi++])
static void lstm(const f32 *x, int T, int xs, f32 *y, int ys) { // two directions of 256 each; y[t] gets 512 values
  uint32_t mark = top; f32 *g = F(T * 1024), *r = F(1024), *c = F(256); for (int d = 0; d < 2; d++) { const Lin *wi = NL, *wh = NL; lin(wi, x, T, xs, g, 1024); memset(c, 0, 1024); A16 static f32 h[256]; memset(h, 0, 1024);
    for (int k = 0; k < T; k++) { int t = d ? T - 1 - k : k; f32 *a = g + t * 1024, *o = y + t * ys + d * 256; lin(wh, h, 1, 256, r, 1024); for (int i = 0; i < 256; i += 4) { V ig = vsig(ADD(LD(a + i), LD(r + i))), fg = vsig(ADD(LD(a + 256 + i), LD(r + 256 + i))), gg = vtanh(ADD(LD(a + 512 + i), LD(r + 512 + i))), og = vsig(ADD(LD(a + 768 + i), LD(r + 768 + i))), n = FMA(fg, LD(c + i), MUL(ig, gg)); ST(c + i, n); n = MUL(og, vtanh(n)); ST(h + i, n); ST(o + i, n); } } } top = mark; }
static f32 ids[512], style[256] A16; static f32 *D, *TX, *raw, *EN, *F0, *EG, *AU, *Zin, *H, *SPEC; static int Tn, Fn, Mn;
EX(p_ids) f32 *p_ids(void) { return ids; } EX(p_style) f32 *p_style(void) { return style; } EX(p_raw) f32 *p_raw(void) { return raw; } EX(p_f0) f32 *p_f0(void) { return F0; } EX(p_energy) f32 *p_energy(void) { return EG; } EX(p_audio) f32 *p_audio(void) { return AU; } EX(p_d) f32 *p_d(void) { return D; } EX(p_t) f32 *p_t(void) { return TX; } EX(p_spec) f32 *p_spec(void) { return SPEC; }
static int L_text, V_text, L_mel, V_mel, L_snd, V_snd, L_voc, V_voc; static f32 *MEL, *OA, *OE; static int Vdone;
static int32_t map_[4096]; EX(p_map) int32_t *p_map(void) { return map_; }

static void begin(void) { top = keep; Q = get(32 * 3616); }
EX(text) int text(int T) { // ids (as numbers), style -> D [T,640], raw [T], TX [T,512]
  begin(); li = vi = 0; Tn = T; const f32 *st = style + 128; D = F(T * 640); raw = F(T); TX = F(T * 512); uint32_t mark = top;
  { const f32 *we = NV, *pe = NV, *lg = NV, *lb = NV; f32 *e = F(T * 128), *x = F(T * 768); for (int t = 0; t < T; t++) { const f32 *a = we + (int)ids[t] * 128, *b = pe + t * 128; f32 *o = e + t * 128; for (int i = 0; i < 128; i++) o[i] = a[i] + b[i]; norm(o, 128, 1e-12f, lg, lb, o); }
    lin(NL, e, T, 128, x, 768); const Lin *q = NL, *k = NL, *v = NL, *de = NL, *f1 = NL, *f2 = NL; const f32 *ag = NV, *ab = NV, *fg = NV, *fb = NV; f32 *a = F(T * 768), *b = F(T * 768), *c = F(T * 768), *o = F(T * 768), *u = F(T * 2048), *kt = F(T * 64 + 64), *sc = F(T + 8); int T4 = (T + 3) & ~3; f32 *KT = F(64 * T4);
    for (int ly = 0; ly < 12; ly++) { lin(q, x, T, 768, a, 768); lin(k, x, T, 768, b, 768); lin(v, x, T, 768, c, 768); memset(o, 0, T * 768 * 4);
      for (int hd = 0; hd < 12; hd++) { for (int i = 0; i < 64; i++) for (int t = 0; t < T4; t++) KT[i * T4 + t] = t < T ? b[t * 768 + hd * 64 + i] : 0;
        for (int t = 0; t < T; t++) { const f32 *qq = a + t * 768 + hd * 64; f32 mx = -1e30f; for (int j = 0; j < T4; j += 16) { int w = T4 - j < 16 ? T4 - j : 16; V s0 = SP(0), s1 = s0, s2 = s0, s3 = s0; if (w == 16) { for (int i = 0; i < 64; i++) { V z = SP(qq[i]); const f32 *r = KT + i * T4 + j; s0 = FMA(z, LD(r), s0); s1 = FMA(z, LD(r + 4), s1); s2 = FMA(z, LD(r + 8), s2); s3 = FMA(z, LD(r + 12), s3); } ST(sc + j, s0); ST(sc + j + 4, s1); ST(sc + j + 8, s2); ST(sc + j + 12, s3); } else for (int m = 0; m < w; m += 4) { s0 = SP(0); for (int i = 0; i < 64; i++) s0 = FMA(SP(qq[i]), LD(KT + i * T4 + j + m), s0); ST(sc + j + m, s0); } }
          for (int j = 0; j < T; j++) if (sc[j] > mx) mx = sc[j]; for (int j = T; j < T4; j++) sc[j] = -1e30f; V m = SP(-mx * .125f), e8 = SP(.125f), sum = SP(0); for (int j = 0; j < T4; j += 4) { V e = vexp(FMA(LD(sc + j), e8, m)); ST(sc + j, e); sum = ADD(sum, e); } A16 f32 z[4]; ST(z, sum); f32 inv = 1.f / (z[0] + z[1] + z[2] + z[3]);
          f32 *oo = o + t * 768 + hd * 64; V r[16]; for (int i = 0; i < 16; i++) r[i] = SP(0); for (int j = 0; j < T; j++) { V w = SP(sc[j] * inv); const f32 *vv = c + j * 768 + hd * 64; for (int i = 0; i < 16; i++) r[i] = FMA(w, LD(vv + i * 4), r[i]); } for (int i = 0; i < 16; i++) ST(oo + i * 4, r[i]); } }
      lin(de, o, T, 768, a, 768); for (int t = 0; t < T; t++) { f32 *p = a + t * 768, *r = x + t * 768; for (int i = 0; i < 768; i += 4) ST(p + i, ADD(LD(p + i), LD(r + i))); norm(p, 768, 1e-12f, ag, ab, p); }
      lin(f1, a, T, 768, u, 2048); for (int i = 0; i < T * 2048; i += 4) ST(u + i, vgelun(LD(u + i))); lin(f2, u, T, 2048, x, 768); for (int t = 0; t < T; t++) { f32 *p = a + t * 768, *r = x + t * 768; for (int i = 0; i < 768; i += 4) ST(r + i, ADD(LD(p + i), LD(r + i))); norm(r, 768, 1e-12f, fg, fb, r); } }
    lin(NL, x, T, 768, D, 640); }
  top = mark; for (int t = 0; t < T; t++) memcpy(D + t * 640 + 512, st, 512); f32 *y = F(T * 512), *g = F(1024);
  for (int k = 0; k < 3; k++) { lstm(D, T, 640, y, 512); lin(NL, st, 1, 128, g, 1024); for (int i = 0; i < 512; i++) g[i] += 1; for (int t = 0; t < T; t++) norm(y + t * 512, 512, 1e-5f, g, g + 512, D + t * 640); }
  lstm(D, T, 640, y, 512); f32 *pr = F(T * 56); lin(NL, y, T, 512, pr, 56); for (int t = 0; t < T; t++) { V s = SP(0); f32 *p = pr + t * 56; p[50] = p[51] = -1e3f; for (int i = 0; i < 52; i += 4) s = ADD(s, vsig(LD(p + i))); A16 f32 m[4]; ST(m, s); raw[t] = m[0] + m[1] + m[2] + m[3]; }
  { const f32 *em = NV; f32 *x = y, *z = F(T * 512); for (int t = 0; t < T; t++) memcpy(x + t * 512, em + (int)ids[t] * 512, 2048); for (int k = 0; k < 3; k++) { conv(NL, x, T, 512, 5, z, 512); const f32 *gg = NV, *bb = NV; for (int t = 0; t < T; t++) norm(z + t * 512, 512, 1e-5f, gg, bb, z + t * 512); lrelu(z, T * 512); f32 *w = x; x = z; z = w; } lstm(x, T, 512, TX, 512); }
  top = mark; L_mel = li; V_mel = vi; return failed ? -1 : T; }

static void adain(const f32 *x, int T, int C, const f32 *st, f32 *y) { f32 g[2184] A16; f32 mu[1092] A16, sd[1092] A16; lin(NL, st, 1, 128, g, 2184); memset(mu, 0, C * 4); memset(sd, 0, C * 4); for (int t = 0; t < T; t++) for (int i = 0; i < C; i += 4) ST(mu + i, ADD(LD(mu + i), LD(x + t * C + i))); V r = SP(1.f / T); for (int i = 0; i < C; i += 4) ST(mu + i, MUL(LD(mu + i), r)); for (int t = 0; t < T; t++) for (int i = 0; i < C; i += 4) { V d = SUB(LD(x + t * C + i), LD(mu + i)); ST(sd + i, FMA(d, d, LD(sd + i))); }
  for (int i = 0; i < C; i += 4) ST(sd + i, wasm_f32x4_div(ADD(SP(1), LD(g + i)), wasm_f32x4_sqrt(FMA(LD(sd + i), r, SP(1e-5f))))); for (int t = 0; t < T; t++) for (int i = 0; i < C; i += 4) ST(y + t * C + i, FMA(SUB(LD(x + t * C + i), LD(mu + i)), LD(sd + i), LD(g + C + i))); }
static f32 *resblk(f32 *x, int *pT, int Ci, int Co, int up, const f32 *st) { int T = *pT, T2 = up ? 2 * T : T; f32 *a = F(T * Ci), *b, *c = F(T2 * Co); adain(x, T, Ci, st, a); lrelu(a, T * Ci); b = a;
  if (up) { const f32 *w = NV, *bi = NV; b = F(T2 * Ci); for (int t = 0; t < T; t++) for (int i = 0; i < Ci; i += 4) { V v = LD(a + t * Ci + i), n = t + 1 < T ? LD(a + (t + 1) * Ci + i) : SP(0), q = LD(bi + i); ST(b + 2 * t * Ci + i, FMA(v, LD(w + Ci + i), q)); ST(b + (2 * t + 1) * Ci + i, FMA(v, LD(w + 2 * Ci + i), FMA(n, LD(w + i), q))); } }
  conv(NL, b, T2, Ci, 3, c, Co); f32 *d = F(T2 * Co), *e = F(T2 * Co); adain(c, T2, Co, st, d); lrelu(d, T2 * Co); conv(NL, d, T2, Co, 3, e, Co); f32 *s = x; if (Ci != Co) { s = F(T * Co); lin(NL, x, T, Ci, s, Co); } V h = SP(.70710678f); for (int t = 0; t < T2; t++) for (int i = 0; i < Co; i += 4) ST(e + t * Co + i, MUL(ADD(LD(e + t * Co + i), LD(s + (up ? t / 2 : t) * Co + i)), h)); *pT = T2; return e; }
EX(melody) int melody(int Fr) { // map_ [Fr]: the symbol of every frame -> F0, EG [2 Fr]
  li = L_mel; vi = V_mel; Fn = Fr; F0 = F(2 * Fr); EG = F(2 * Fr); uint32_t mark = top; f32 *en = F(Fr * 640), *x = F(Fr * 512); for (int f = 0; f < Fr; f++) memcpy(en + f * 640, D + map_[f] * 640, 2560); lstm(en, Fr, 640, x, 512); uint32_t m2 = top;
  for (int k = 0; k < 2; k++) { int T = Fr; f32 *y = resblk(x, &T, 512, 512, 0, style + 128); y = resblk(y, &T, 512, 256, 1, style + 128); y = resblk(y, &T, 256, 256, 0, style + 128); lin(NL, y, T, 256, k ? EG : F0, 1); top = m2; } top = mark; L_snd = li; V_snd = vi; return failed ? -1 : 2 * Fr; }

static void depth(const f32 *x, int T, const f32 *w, const f32 *b, f32 *y) { for (int t = 0; t < T; t++) { f32 *o = y + t * 512; int a = t < 3 ? 3 - t : 0, e = T - t < 4 ? 3 + T - t : 7; for (int i = 0; i < 512; i += 4) { V s = LD(b + i); for (int k = a; k < e; k++) s = FMA(LD(x + (t + k - 3) * 512 + i), LD(w + k * 512 + i), s); ST(o + i, s); } } }
static f32 mylog(f32 x) { union { f32 f; int32_t i; } u = { x }; int e = (u.i >> 23) - 127; u.i = (u.i & 0x7fffff) | 0x3f800000; f32 m = u.f; if (m > 1.41421356f) { m *= .5f; e++; } f32 z = (m - 1) / (m + 1), s = z * z; return 2 * z * (1 + s * (1 / 3.f + s * (.2f + s * (1 / 7.f + s / 9.f)))) + e * .69314718f; }
static void lerp(const f32 *z, int n, int C, int stride, f32 hop, f32 off, int M, f32 *y, int ys) { for (int j = 0; j < M; j++) { f32 p = (j * 256.f - off) / hop; if (p < 0) p = 0; if (p > n - 1) p = n - 1; int lo = (int)p; if (lo > n - 2) lo = n > 1 ? n - 2 : 0; int hi = lo + 1 < n ? lo + 1 : n - 1; f32 w = p - lo; const f32 *a = z + lo * stride, *b = z + hi * stride; for (int i = 0; i < C; i++) y[j * ys + i] = a[i] * (1 - w) + b[i] * w; } }
static void mlp(const Lin *a, const Lin *b, const f32 *gm, const f32 *d, const f32 *sc, const f32 *sh, const f32 *ng, const f32 *nb, int M, f32 *h) { uint32_t mark = top; f32 *n = F(32 * 512), *u = F(32 * 1536), *y = F(32 * 512); for (int t0 = 0; t0 < M; t0 += 32) { int m = M - t0 < 32 ? M - t0 : 32; for (int t = 0; t < m; t++) norm(d + (t0 + t) * 512, 512, 1e-6f, sc ? sc : ng, sc ? sh : nb, n + t * 512); lin(a, n, m, 512, u, 1536); for (int i = 0; i < m * 1536; i += 4) ST(u + i, vgelu(LD(u + i))); lin(b, u, m, 1536, y, 512); for (int t = 0; t < m; t++) for (int i = 0; i < 512; i += 4) { f32 *p = h + (t0 + t) * 512 + i; ST(p, FMA(LD(y + t * 512 + i), LD(gm + i), LD(p))); } } top = mark; }
static int L_fine, V_fine;
EX(fine_from_here) void fine_from_here(void) { L_fine = nl; V_fine = nv; }
static f32 *Zi; static int Hdone; EX(p_mel) f32 *p_mel(void) { return MEL; }
EX(prepare) int prepare(void) { // uses TX, map_, F0, EG -> the rows for the head
  int Fr = Fn, N = 600 * Fr, M = Mn = N / 256 + 1; AU = F(N + 2048); SPEC = F(M * 1032); MEL = F(M * 100); { int all = (M - 1) * 256 + 1024; OA = F(all); OE = F(all); memset(OA, 0, all * 4); memset(OE, 0, all * 4); } Vdone = 0; f32 *z = Zi = F(M * 516); Hdone = 0; uint32_t mark0 = top; f32 *c = F(2 * Fr * 3), *tx = F(Fr * 512); for (int f = 0; f < Fr; f++) memcpy(tx + f * 512, TX + map_[f] * 512, 2048);
  for (int i = 0; i < 2 * Fr; i++) { f32 f = F0[i], v = f > 10 ? 1 : 0; c[3 * i] = v ? mylog(f) - 5 : 0; c[3 * i + 1] = v; c[3 * i + 2] = EG[i]; } lerp(tx, Fr, 512, 512, 600, 300, M, z, 515); lerp(c, 2 * Fr, 3, 3, 300, 150, M, z + 512, 515);
    top = mark0; return failed ? -1 : M; }
// The mel frames 0..upto. The network looks at the average of all frames that it is given, so a part alone differs a little from
// the whole. from: frames before this one have been used already and stay, and the next 24 change over smoothly.
EX(head) int head(int from, int upto) { if (upto > Mn) upto = Mn; int M = upto; f32 *z = Zi; uint32_t mark = top; li = L_snd; vi = V_snd;
  f32 *h = F(M * 512), *d = F(M * 512), *g = F(1024), *q = F(1024), *lo = F(64), *ms = F(1024); { uint32_t m2 = top; conv(NL, z, M, 515, 7, h, 512); top = m2; } const f32 *a = NV, *b = NV; for (int t = 0; t < M; t++) norm(h + t * 512, 512, 1e-6f, a, b, h + t * 512);
  for (int k = 0; k < 16; k++) { const f32 *w = NV, *bi = NV; depth(h, M, w, bi, d); V r = SP(1.f / M); memset(ms, 0, 4096); for (int t = 0; t < M; t++) for (int i = 0; i < 512; i += 4) ST(ms + i, ADD(LD(ms + i), LD(d + t * 512 + i))); for (int i = 0; i < 512; i += 4) ST(ms + i, MUL(LD(ms + i), r)); for (int t = 0; t < M; t++) for (int i = 0; i < 512; i += 4) { V v = SUB(LD(d + t * 512 + i), LD(ms + i)); ST(ms + 512 + i, FMA(v, v, LD(ms + 512 + i))); } for (int i = 512; i < 1024; i += 4) ST(ms + i, wasm_f32x4_sqrt(FMA(LD(ms + i), r, SP(1e-5f))));
    norm(ms, 1024, 1e-5f, 0, 0, ms); lin(NL, ms, 1, 1024, lo, 64); for (int i = 0; i < 64; i += 4) ST(lo + i, vgelu(LD(lo + i))); lin(NL, lo, 1, 64, g, 1024); lin(NL, style, 1, 128, q, 1024); for (int i = 0; i < 1024; i++) g[i] += q[i] + (i < 512 ? 1 : 0); const Lin *p1 = NL, *p2 = NL; mlp(p1, p2, NV, d, g, g + 512, 0, 0, M, h); }
  a = NV; b = NV; for (int t = 0; t < M; t++) norm(h + t * 512, 512, 1e-6f, a, b, h + t * 512); f32 *o = F(M * 100); lin(NL, h, M, 512, o, 100); L_voc = li; V_voc = vi;
  int keepn = from ? from : 0; for (int t = 0; t < M; t++) { f32 w = t < keepn ? 0 : t < keepn + 24 && keepn ? (t - keepn + 1) / 25.f : 1; if (w == 0) continue; for (int i = 0; i < 100; i++) { f32 *p = MEL + t * 100 + i; *p += (o[t * 100 + i] - *p) * w; } } if (upto < Mn) for (int t = M; t < Mn; t++) memcpy(MEL + t * 100, o + (M - 1) * 100, 400); Hdone = upto; top = mark; return failed ? -1 : M; }
// Frames Vdone..b of the spectrum. The network sees 27 frames to each side, so pieces give exactly the same result as the whole.
static void vocoder(int b) { li = L_voc; vi = V_voc; int a0 = Vdone, A = a0 - 27 < 0 ? 0 : a0 - 27, B = b + 27 > Mn ? Mn : b + 27, M = B - A; uint32_t mark = top; f32 *mel = MEL + A * 100, *h = F(M * 512), *d = F(M * 512); { uint32_t m2 = top; conv(NL, mel, M, 100, 7, h, 512); top = m2; } const f32 *a = NV, *bb = NV; for (int t = 0; t < M; t++) norm(h + t * 512, 512, 1e-6f, a, bb, h + t * 512);
  for (int k = 0; k < 8; k++) { const f32 *w = NV, *bi = NV; depth(h, M, w, bi, d); const f32 *ng = NV, *nb = NV; const Lin *p1 = NL, *p2 = NL; mlp(p1, p2, NV, d, 0, 0, ng, nb, M, h); } a = NV; bb = NV; int o = a0 - A, n = b - a0; for (int t = 0; t < n; t++) norm(h + (o + t) * 512, 512, 1e-6f, a, bb, h + (o + t) * 512); lin(NL, h + o * 512, n, 512, SPEC + a0 * 1026, 1026); top = mark; }

// ---- spectrum to samples
static f32 tw[1024], win[1024]; static int ready;
static void sc(f32 x, f32 *s, f32 *c) { f32 n = __builtin_rintf(x * .15915494f); x -= n * 6.28318531f; f32 q = __builtin_rintf(x * .63661977f); int k = (int)q; x -= q * 1.57079633f; f32 z = x * x, a = x * (1 + z * (-1 / 6.f + z * (1 / 120.f - z / 5040.f))), b = 1 + z * (-.5f + z * (1 / 24.f + z * (-1 / 720.f + z / 40320.f))); switch (k & 3) { case 0: *s = a; *c = b; break; case 1: *s = b; *c = -a; break; case 2: *s = -a; *c = -b; break; default: *s = -b; *c = a; } }
static f32 ex1(f32 x) { A16 f32 m[4]; ST(m, vexp(SP(x))); return m[0]; }
// The next n frames as samples: returns how many samples of p_audio are ready in all, and all of them at the end.
EX(sound) int sound(int n) { int b = Vdone + n > Mn - 8 ? Mn : Vdone + n, a0 = Vdone, was = a0 ? a0 * 256 - 512 : 0; if (was < 0) was = 0; vocoder(b); int N = 600 * Fn; if (!ready) { for (int i = 0; i < 512; i++) sc(6.28318531f * i / 1024, tw + 2 * i + 1, tw + 2 * i); for (int i = 0; i < 1024; i++) { f32 s, c; sc(6.28318531f * i / 1024, &s, &c); win[i] = .5f - .5f * c; } ready = 1; }
  uint32_t mark = top; int all = (Mn - 1) * 256 + 1024; f32 *o = OA, *e = OE, *re = F(512), *im = F(512), *xr = F(520), *xi = F(520);
  for (int m = a0; m < b; m++) { const f32 *S = SPEC + m * 1026; for (int k = 0; k <= 512; k++) { f32 g = ex1(S[k]), s, c; if (g > 100) g = 100; sc(S[513 + k], &s, &c); xr[k] = g * c; xi[k] = g * s; } xi[0] = xi[512] = 0;
    for (int k = 0; k < 512; k++) { f32 ar = xr[k], ai = xi[k], br = xr[512 - k], bi = -xi[512 - k], sr = ar + br, si = ai + bi, dr = ar - br, di = ai - bi, c = tw[2 * k], s = tw[2 * k + 1], tr = dr * c - di * s, ti = dr * s + di * c; int j = 0; for (int q = 0; q < 9; q++) j |= ((k >> q) & 1) << (8 - q); re[j] = sr - ti; im[j] = si + tr; }
    for (int h = 1; h < 512; h <<= 1) { int st = 512 / h; for (int i = 0; i < 512; i += 2 * h) for (int k = 0; k < h; k++) { f32 c = tw[2 * k * st], s = tw[2 * k * st + 1], r = re[i + k + h], q = im[i + k + h], tr = r * c - q * s, ti = r * s + q * c; re[i + k + h] = re[i + k] - tr; im[i + k + h] = im[i + k] - ti; re[i + k] += tr; im[i + k] += ti; } }
    f32 *p = o + m * 256, *v = e + m * 256; for (int i = 0; i < 1024; i++) { f32 x = (i & 1 ? im[i >> 1] : re[i >> 1]) / 1024; p[i] += x * win[i]; v[i] += win[i] * win[i]; } }
  int upto = b == Mn ? N : b * 256 - 512; if (upto < 0) upto = 0; for (int i = was; i < upto; i++) { int j = i + 512; AU[i] = j < all - 512 && e[j] > 1e-9f ? o[j] / e[j] : 0; } top = mark; Vdone = b; return failed ? -1 : upto; }

// ---- The original sound stage of Kokoro: slower and finer. It needs the whole piece at once, because every layer looks at the whole piece.
// A convolution with gaps between its frames. Blocks of 96 frames share one scale, so that no row is rounded more than once.
static void dconv(const Lin *l, const f32 *x, int T, int C, int k, int gap, f32 *y, int ys) {
  int h = k / 2 * gap, G = C >> 2, i4 = l->in4; int8_t *q = (int8_t *)Q; int sum[96 + 52]; const f32 *is = l->is;
  for (int t0 = 0; t0 < T; t0 += 96) { int n = T - t0 < 96 ? T - t0 : 96, R = n + 2 * h, a = t0 - h, r0 = a < 0 ? -a : 0, r1 = a + R > T ? T - a : R; V lo = SP(0), hi = lo;
    for (int r = r0; r < r1; r++) { const f32 *p = x + (a + r) * C; for (int i = 0; i < C; i += 4) { V v = MUL(LD(p + i), LD(is + i)); lo = wasm_f32x4_pmin(lo, v); hi = wasm_f32x4_pmax(hi, v); } }
    A16 f32 m[8]; ST(m, lo); ST(m + 4, hi); f32 mn = 0, mx = 0; for (int i = 0; i < 4; i++) { if (m[i] < mn) mn = m[i]; if (m[4 + i] > mx) mx = m[4 + i]; } f32 d = (mx - mn) / 255.f; if (d < 1e-12f) d = 1e-12f; f32 zp = __builtin_rintf(-mn / d) - 128.f; V rr = SP(1.f / d), oo = SP(zp);
    for (int r = 0; r < R; r++) { int8_t *o = q + r * C; if (r < r0 || r >= r1) { memset(o, (int)zp & 255, C); sum[r] = (int)zp * C * 64; continue; } const f32 *p = x + (a + r) * C; V t = wasm_i32x4_splat(0); for (int i = 0; i < C; i += 16) { V c[4]; for (int e = 0; e < 4; e++) c[e] = RND(FMA(MUL(LD(p + i + 4 * e), LD(is + i + 4 * e)), rr, oo)); V v = wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(c[0], c[1]), wasm_i16x8_narrow_i32x4(c[2], c[3])); t = wasm_i32x4_add(t, wasm_i32x4_extadd_pairwise_i16x8(wasm_i16x8_extadd_pairwise_i8x16(v))); ST(o + i, v); } sum[r] = 64 * (wasm_i32x4_extract_lane(t, 0) + wasm_i32x4_extract_lane(t, 1) + wasm_i32x4_extract_lane(t, 2) + wasm_i32x4_extract_lane(t, 3)); }
    V sv = SP(d), zv = SP(-zp);
    for (int o = 0; o < l->out; o += 8) { const int8_t *W = l->w + o * i4; V s0 = MUL(LD(l->s + o), sv), s1 = MUL(LD(l->s + o + 4), sv), b0 = FMA(MUL(zv, LD(l->ws + o)), s0, LD(l->b + o)), b1 = FMA(MUL(zv, LD(l->ws + o + 4)), s1, LD(l->b + o + 4)); int left = l->out - o;
#define FIN(e, A, B) { int u = 0; for (int j = 0; j < k; j++) u += sum[t + (e) + j * gap]; V uv = wasm_i32x4_splat(u), r0_ = FMA(wasm_f32x4_convert_i32x4(wasm_i32x4_sub(A, uv)), s0, b0), r1_ = FMA(wasm_f32x4_convert_i32x4(wasm_i32x4_sub(B, uv)), s1, b1); f32 *z = y + (t0 + t + (e)) * ys + o; if (left >= 8) { ST(z, r0_); ST(z + 4, r1_); } else { A16 f32 w_[8]; ST(w_, r0_); ST(w_ + 4, r1_); for (int j = 0; j < left; j++) z[j] = w_[j]; } }
      int t = 0; for (; t + 4 <= n; t += 4) { const int8_t *w = W; V a0 = wasm_i32x4_splat(0), a1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0, e0 = a0, e1 = a0; for (int j = 0; j < k; j++) { const int8_t *q0 = q + (t + j * gap) * C, *q1 = q0 + C, *q2 = q1 + C, *q3 = q2 + C; for (int g = 0; g < G; g++, w += 32) { V u = LD(w), v = LD(w + 16), p = SPL(q0 + 4 * g); a0 = DOT(u, p, a0); a1 = DOT(v, p, a1); p = SPL(q1 + 4 * g); c0 = DOT(u, p, c0); c1 = DOT(v, p, c1); p = SPL(q2 + 4 * g); d0 = DOT(u, p, d0); d1 = DOT(v, p, d1); p = SPL(q3 + 4 * g); e0 = DOT(u, p, e0); e1 = DOT(v, p, e1); } } FIN(0, a0, a1) FIN(1, c0, c1) FIN(2, d0, d1) FIN(3, e0, e1) }
      for (; t < n; t++) { const int8_t *w = W; V a0 = wasm_i32x4_splat(0), a1 = a0; for (int j = 0; j < k; j++) { const int8_t *q0 = q + (t + j * gap) * C; for (int g = 0; g < G; g++, w += 32) { V p = SPL(q0 + 4 * g); a0 = DOT(LD(w), p, a0); a1 = DOT(LD(w + 16), p, a1); } } FIN(0, a0, a1) } } } }
static inline V vsin2(V y) { y = FMA(wasm_f32x4_nearest(MUL(y, SP(.318309886f))), SP(-3.14159265f), y); V z = MUL(y, y), p = SP(2.6e-6f); p = FMA(p, z, SP(-1.98074e-4f)); p = FMA(p, z, SP(8.3330255e-3f)); p = FMA(p, z, SP(-.16666657f)); p = FMA(MUL(p, z), y, y); return MUL(p, p); }
static void snake(f32 *x, int T, int C, const f32 *al, const f32 *ia) { for (int t = 0; t < T; t++, x += C) for (int i = 0; i < C; i += 4) { V v = LD(x + i); ST(x + i, FMA(vsin2(MUL(v, LD(al + i))), LD(ia + i), v)); } }
static void sblock(f32 *x, int T, int C, int k, f32 *a, f32 *b) { static const int gap[3] = { 1, 3, 5 }; for (int i = 0; i < 3; i++) { adain(x, T, C, style, a); const f32 *al = NV, *ia = NV; snake(a, T, C, al, ia); dconv(NL, a, T, C, k, gap[i], b, C); adain(b, T, C, style, b); al = NV; ia = NV; snake(b, T, C, al, ia); dconv(NL, b, T, C, k, 1, a, C); int n = T * C; for (int j = 0; j < n; j += 4) ST(x + j, ADD(LD(x + j), LD(a + j))); } }
static f32 myatan2(f32 y, f32 x) { f32 ax = x < 0 ? -x : x, ay = y < 0 ? -y : y; if (ax + ay < 1e-20f) return 0; int sw = ay > ax; f32 z = sw ? ax / ay : ay / ax, s = z * z, r = z * (.99997726f + s * (-.33262347f + s * (.19354346f + s * (-.11643287f + s * (.05265332f - s * .01172120f))))); if (sw) r = 1.57079633f - r; if (x < 0) r = 3.14159265f - r; return y < 0 ? -r : r; }
static f32 cs20[40], h20[20]; static int r20;
static f32 mytanh(f32 x) { A16 f32 m[4]; ST(m, vtanh(SP(x))); return m[0]; }
EX(fine) int fine(void) { // uses TX, map_, F0, EG and style -> AU
  li = L_fine; vi = V_fine; int Fr = Fn, N = 600 * Fr, T2 = 2 * Fr; if (!r20) { for (int i = 0; i < 20; i++) { sc(6.28318531f * i / 20, cs20 + 2 * i + 1, cs20 + 2 * i); h20[i] = .5f - .5f * cs20[2 * i]; } r20 = 1; }
  AU = F(N + 64); uint32_t m0 = top; f32 *x;
  { const f32 *fw = NV, *nw = NV; f32 *c = F(Fr * 2), *e = F(Fr * 516), *r = F(Fr * 64), *tx = F(Fr * 512); for (int f = 0; f < Fr; f++) { memcpy(tx + f * 512, TX + map_[f] * 512, 2048); for (int g = 0; g < 2; g++) { const f32 *w = g ? nw : fw, *z = g ? EG : F0; c[2 * f + g] = w[3] + (f ? w[0] * z[2 * f - 1] : 0) + w[1] * z[2 * f] + (2 * f + 1 < T2 ? w[2] * z[2 * f + 1] : 0); } memcpy(e + f * 516, tx + f * 512, 2048); e[f * 516 + 512] = c[2 * f]; e[f * 516 + 513] = c[2 * f + 1]; e[f * 516 + 514] = e[f * 516 + 515] = 0; }
    int T = Fr; x = resblk(e, &T, 516, 1024, 0, style); lin(NL, tx, Fr, 512, r, 64); f32 *u = F(Fr * 1092); for (int k = 0; k < 4; k++) { for (int f = 0; f < Fr; f++) { f32 *p = u + f * 1092; memcpy(p, x + f * 1024, 4096); memcpy(p + 1024, r + f * 64, 256); p[1088] = c[2 * f]; p[1089] = c[2 * f + 1]; p[1090] = p[1091] = 0; } x = resblk(u, &T, 1092, k < 3 ? 1024 : 512, k == 3, style); } }
  f32 *keepx = (f32 *)m0; for (int i = 0; i < T2 * 512; i++) keepx[i] = x[i]; x = keepx; top = m0; x = F(T2 * 512); // moved down, over what is no longer needed
  // the tone: nine harmonics, then its short spectrum, 22 numbers for every 5 samples
  int S1 = 20 * Fr, S2 = 120 * Fr + 1; f32 *hs = F(S2 * 24 + 16); { uint32_t m1 = top; const f32 *lw = NV; f32 *cum = F(T2 + 1), *w = F(N + 24); double acc = 0; for (int i = 0; i < T2; i++) { acc += F0[i] / 24000.0; cum[i] = (f32)(acc * 300 - (double)(long long)(acc * 300)); }
    // phase between frames in turns: from cum[i] it grows by 300 F0[i+1] / 24000
    for (int n = 0; n < N; n++) { f32 pos = (n + .5f) / 300.f - .5f; int i = pos < 0 ? 0 : (int)pos; f32 fr = pos < 0 ? 0 : pos - i, ph = cum[i] + (i + 1 < T2 ? fr * F0[i + 1] / 80.f : 0), v = lw[9], half_ = pos >= 0 && i + 1 < T2 && F0[i + 1] < 0 ? .5f : 0; /* as the original does, where the next frame is below zero */ if (F0[n / 300] > 10) for (int g = 1; g <= 9; g++) { f32 s, c, q = ph * g + half_; q -= (f32)(int)q; sc(q * 6.28318531f, &s, &c); v += .1f * lw[g - 1] * s; } w[n + 10] = mytanh(v); }
    for (int i = 0; i < 10; i++) { w[i] = w[20 - i]; w[N + 10 + i] = w[N + 8 - i]; }
    for (int t = 0; t < S2; t++) { const f32 *p = w + t * 5; f32 *o = hs + t * 24; for (int b = 0; b <= 10; b++) { f32 re = 0, im = 0; for (int i = 0; i < 20; i++) { f32 v = p[i] * h20[i]; int z = i * b % 20; re += v * cs20[2 * z]; im -= v * cs20[2 * z + 1]; } o[b] = __builtin_sqrtf(re * re + im * im); o[11 + b] = b == 0 || b == 10 ? (re < 0 ? 3.14159265f : 0) : myatan2(im, re); } o[22] = o[23] = 0; } top = m1; }
  uint32_t m2 = top; f32 *y = F(S1 * 256), *a = F(S1 * 256), *b = F(S1 * 256), *w = F(S1 * 256), *z = F(S1 * 256);
  for (int stage = 0; stage < 2; stage++) { int T = stage ? S2 : S1, C = stage ? 128 : 256, Ci = 2 * C, Ti = stage ? S1 : T2, up = stage ? 6 : 10, pd = up / 2; if (stage) { f32 *g = (f32 *)m2; for (int i = 0; i < S1 * 256; i++) g[i] = z[i]; top = m2; x = F(S1 * 256); y = F(S2 * 128); a = F(S2 * 128); b = F(S2 * 128); w = F(S2 * 128); z = F(S2 * 128); if (failed) return -1; }
    { V n1 = SP(.1f), zr = SP(0); for (int i = 0; i < Ti * Ci; i += 4) { V v = LD(x + i); ST(x + i, wasm_v128_bitselect(MUL(v, n1), v, wasm_f32x4_lt(v, zr))); } }
    { uint32_t m = top; const Lin *l = NL; if (stage) lin(l, hs, S2, 24, y, 128); else { f32 *u = F(32 * 288); for (int t0 = 0; t0 < S1; t0 += 32) { int n = S1 - t0 < 32 ? S1 - t0 : 32; for (int t = 0; t < n; t++) for (int j = 0; j < 12; j++) { int s = (t0 + t) * 6 + j - 3; f32 *d = u + t * 288 + j * 24; if (s < 0 || s >= S2) memset(d, 0, 96); else memcpy(d, hs + s * 24, 96); } lin(l, u, n, 288, y + t0 * 256, 256); } } top = m; }
    sblock(y, T, C, stage ? 11 : 7, a, b);
    { uint32_t m = top; f32 *u = F((Ti + 1) * 2 * Ci), *v = F((Ti + 1) * C); for (int t = 0; t <= Ti; t++) { if (t < Ti) memcpy(u + t * 2 * Ci, x + t * Ci, Ci * 4); else memset(u + t * 2 * Ci, 0, Ci * 4); if (t) memcpy(u + t * 2 * Ci + Ci, x + (t - 1) * Ci, Ci * 4); else memset(u + Ci, 0, Ci * 4); }
      for (int j = 0; j < up; j++) { lin(NL, u, Ti + 1, 2 * Ci, v, C); for (int t = 0; t <= Ti; t++) { int n = t * up + j - pd; if (n < 0 || n >= Ti * up) continue; f32 *o = y + (n + stage) * C; const f32 *p = v + t * C; for (int i = 0; i < C; i += 4) ST(o + i, ADD(LD(o + i), LD(p + i))); if (stage && n == 1) for (int i = 0; i < C; i += 4) ST(y + i, ADD(LD(y + i), LD(p + i))); } } top = m; }
    memset(z, 0, T * C * 4); static const int ks[3] = { 3, 7, 11 }; V th = SP(1 / 3.f); for (int r = 0; r < 3; r++) { memcpy(w, y, T * C * 4); sblock(w, T, C, ks[r], a, b); for (int i = 0; i < T * C; i += 4) ST(z + i, FMA(LD(w + i), th, LD(z + i))); } }
  { V n1 = SP(.01f), zr = SP(0); for (int i = 0; i < S2 * 128; i += 4) { V v = LD(z + i); ST(z + i, wasm_v128_bitselect(MUL(v, n1), v, wasm_f32x4_lt(v, zr))); } dconv(NL, z, S2, 128, 7, 1, a, 24); memset(b, 0, (N + 40) * 4);
    for (int t = 0; t < S2; t++) { const f32 *p = a + t * 24; f32 re[11], im[11]; for (int k = 0; k <= 10; k++) { f32 m = ex1(p[k]), s, c, q; sc(p[11 + k], &q, &c); sc(q, &s, &c); re[k] = m * c; im[k] = k == 0 || k == 10 ? 0 : m * s; } f32 *o = b + t * 5; for (int i = 0; i < 20; i++) { f32 v = re[0] + (i & 1 ? -re[10] : re[10]); for (int k = 1; k < 10; k++) { int zz = i * k % 20; v += 2 * (re[k] * cs20[2 * zz] - im[k] * cs20[2 * zz + 1]); } o[i] += v * h20[i] / 20; } }
    for (int i = 0; i < N; i++) { f32 e = 0; for (int t = (i + 10) / 5 - 3; t <= (i + 10) / 5; t++) if (t >= 0 && t < S2) { f32 h = h20[i + 10 - t * 5]; e += h * h; } AU[i] = b[i + 10] / e; } }
  top = m0; return failed ? -1 : N; }
