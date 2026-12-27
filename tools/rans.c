// The packer that belongs to add_packed in engine.c. Build: cc -O2 -shared -fPIC -o rans.so rans.c
#include <stdint.h>
#include <string.h>
long enc(const uint8_t *u, long n, const uint16_t *f, uint16_t *o, long on) { uint32_t cum[256], c = 0, x[4] = {65536, 65536, 65536, 65536}; for (int i = 0; i < 256; i++) { cum[i] = c; c += f[i]; } uint16_t *p = o + on;
  for (long i = n - 1; i >= 0; i--) { uint32_t v = x[i & 3], s = u[i], q = f[s]; if ((uint64_t)v >= ((uint64_t)q << 18)) { *--p = v; v >>= 16; } x[i & 3] = ((v / q) << 14) + v % q + cum[s]; } p -= 8; memcpy(p, x, 16); return o + on - p; }
