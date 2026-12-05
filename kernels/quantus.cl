// Quantus (QTC) QPoW: Poseidon2 / Goldilocks, single absorb + double squeeze.
//
//   hash = poseidon2_squeeze_twice(mining_hash[32] || nonce[64])   (512 bit)
//   valid iff U512::from_big_endian(hash) < target
//
// The 96-byte input becomes 24 felts (4 bytes each, LE) + terminator felt 1
// + padding ONE, then zeros: 4 rate blocks. Blocks 1-2 (mining hash and the
// high half of the nonce) are absorbed on the host into a midstate; the GPU
// absorbs block 3 (low nonce half, last 8 bytes = per-thread counter),
// block 4 (constant padding) and squeezes twice: 3 permutations per nonce.
#include "poseidon2_consts.h"

#define P_MOD 0xFFFFFFFF00000001UL
#define EPS 0xFFFFFFFFUL

// Results are only partially reduced (< 2^64) until gl_canon().
inline ulong gl_add(ulong a, ulong b) {
  ulong s = a + b;
  ulong over = (s < a) ? EPS : 0UL;
  ulong s2 = s + over;
  return s2 + ((s2 < s) ? EPS : 0UL);
}

inline ulong gl_reduce128(ulong lo, ulong hi) {
  ulong hi_hi = hi >> 32;
  ulong hi_lo = hi & EPS;
  ulong t0 = lo - hi_hi;
  if (lo < hi_hi) t0 -= EPS;
  ulong t1 = hi_lo * EPS;
  ulong r = t0 + t1;
  return r + ((r < t0) ? EPS : 0UL);
}

inline ulong gl_mul(ulong a, ulong b) { return gl_reduce128(a * b, mul_hi(a, b)); }
inline ulong gl_canon(ulong a) { return a >= P_MOD ? a - P_MOD : a; }

inline ulong gl_exp7(ulong x) {
  ulong x2 = gl_mul(x, x);
  ulong x3 = gl_mul(x2, x);
  ulong x4 = gl_mul(x2, x2);
  return gl_mul(x3, x4);
}

inline void mat4(ulong* x) {
  ulong t01 = gl_add(x[0], x[1]);
  ulong t23 = gl_add(x[2], x[3]);
  ulong t0123 = gl_add(t01, t23);
  ulong t01123 = gl_add(t0123, x[1]);
  ulong t01233 = gl_add(t0123, x[3]);
  ulong n3 = gl_add(t01233, gl_add(x[0], x[0]));
  ulong n1 = gl_add(t01123, gl_add(x[2], x[2]));
  ulong n0 = gl_add(t01123, t01);
  ulong n2 = gl_add(t01233, t23);
  x[0] = n0; x[1] = n1; x[2] = n2; x[3] = n3;
}

inline void external_linear(ulong* s) {
  mat4(s); mat4(s + 4); mat4(s + 8);
  for (int k = 0; k < 4; k++) {
    ulong sum = gl_add(gl_add(s[k], s[4 + k]), s[8 + k]);
    s[k] = gl_add(s[k], sum);
    s[4 + k] = gl_add(s[4 + k], sum);
    s[8 + k] = gl_add(s[8 + k], sum);
  }
}

inline void poseidon2_permute(ulong* s) {
  external_linear(s);
  for (int r = 0; r < 4; r++) {
    for (int i = 0; i < 12; i++) s[i] = gl_exp7(gl_add(s[i], EXT_INIT_RC[r][i]));
    external_linear(s);
  }
  for (int r = 0; r < 22; r++) {
    s[0] = gl_exp7(gl_add(s[0], INTERNAL_RC[r]));
    ulong sum = s[0];
    for (int i = 1; i < 12; i++) sum = gl_add(sum, s[i]);
    for (int i = 0; i < 12; i++) s[i] = gl_add(sum, gl_mul(s[i], DIAG[i]));
  }
  for (int r = 0; r < 4; r++) {
    for (int i = 0; i < 12; i++) s[i] = gl_exp7(gl_add(s[i], EXT_TERM_RC[r][i]));
    external_linear(s);
  }
}

inline uint bswap32(uint x) { return (x >> 24) | ((x >> 8) & 0xff00u) | ((x << 8) & 0xff0000u) | (x << 24); }

// Computes the 8 output felts (two digests) for one nonce counter.
inline void quantus_hash(__constant ulong* mid, __constant uint* lo_words, ulong counter, ulong* out8) {
  ulong s[12];
  for (int i = 0; i < 12; i++) s[i] = mid[i];
  // block 3: nonce bytes 32..63; bytes 56..63 hold the big-endian counter
  for (int i = 0; i < 6; i++) s[i] = gl_add(s[i], (ulong)lo_words[i]);
  s[6] = gl_add(s[6], (ulong)bswap32((uint)(counter >> 32)));
  s[7] = gl_add(s[7], (ulong)bswap32((uint)counter));
  poseidon2_permute(s);
  // block 4: terminator felt (1), finalize ONE (1), zero padding
  s[0] = gl_add(s[0], 1UL);
  s[1] = gl_add(s[1], 1UL);
  poseidon2_permute(s);
  for (int i = 0; i < 4; i++) out8[i] = gl_canon(s[i]);
  poseidon2_permute(s);
  for (int i = 0; i < 4; i++) out8[4 + i] = gl_canon(s[i]);
}

inline ulong bswap64(ulong x) {
  return ((ulong)bswap32((uint)x) << 32) | (ulong)bswap32((uint)(x >> 32));
}

// results: [0] = count, then (MAX_RESULTS) ulong counters starting at word 2
__kernel void quantus_search(__constant ulong* mid, __constant uint* lo_words, ulong start, ulong target_top,
                             __global uint* results) {
  ulong counter = start + get_global_id(0);
  ulong h[8];
  quantus_hash(mid, lo_words, counter, h);
  // Most significant 64 bits of the big-endian U512 are felt0's LE bytes.
  if (bswap64(h[0]) <= target_top) {
    uint slot = atomic_inc(&results[0]);
    if (slot < 32) {
      results[2 + 2 * slot] = (uint)counter;
      results[3 + 2 * slot] = (uint)(counter >> 32);
    }
  }
}

// Debug / self-test: writes the 8 output felts for each nonce.
__kernel void quantus_hash_dbg(__constant ulong* mid, __constant uint* lo_words, ulong start, __global ulong* out) {
  ulong counter = start + get_global_id(0);
  ulong h[8];
  quantus_hash(mid, lo_words, counter, h);
  for (int i = 0; i < 8; i++) out[get_global_id(0) * 8 + i] = h[i];
}
