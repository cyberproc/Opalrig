// Ergo Autolykos v2 (ergo-core AutolykosPowScheme.hitForVersion2ForMessage)
//
//   M        = BE u64 0..1023 concatenated (8192 bytes)
//   elem(j)  = blake2b256(j BE4 || h BE4 || M)[1..32]        (the table)
//   i        = BE u64(blake2b256(msg || nonce)[24..32]) mod N
//   seed     = elem(i) || msg || nonce                        (71 bytes)
//   idx_k    = BE u32(H[k..k+4]) mod N, H = blake2b256(seed) ++ first 3 bytes
//   f        = sum_k elem(idx_k)                              (big integer)
//   hit      = blake2b256(f as 32-byte BE)  < b
//
// Table entries are stored as 4 little-endian 64-bit limbs of the 248-bit
// value, split across up to 4 buffers to respect CL_DEVICE_MAX_MEM_ALLOC_SIZE.
#include "blake2b.h"

inline ulong bswap64(ulong x) {
  x = ((x & 0x00FF00FF00FF00FFUL) << 8) | ((x >> 8) & 0x00FF00FF00FF00FFUL);
  x = ((x & 0x0000FFFF0000FFFFUL) << 16) | ((x >> 16) & 0x0000FFFF0000FFFFUL);
  return (x << 32) | (x >> 32);
}
inline uint bswap32(uint x) { return (x >> 24) | ((x >> 8) & 0xff00u) | ((x << 8) & 0xff0000u) | (x << 24); }

// Converts a blake2b digest (4 LE words = 32 bytes) into the 248-bit
// number formed by bytes 1..31 (big-endian), as 4 LE limbs.
inline void digest_to_limbs(const ulong* h, ulong* limb) {
  // big-endian 32-byte number B = bswap of words in reverse order
  ulong be0 = bswap64(h[0]), be1 = bswap64(h[1]), be2 = bswap64(h[2]), be3 = bswap64(h[3]);
  limb[0] = be3;
  limb[1] = be2;
  limb[2] = be1;
  limb[3] = be0 & 0x00FFFFFFFFFFFFFFUL;  // drop the first byte
}

// elem(j) for height h: 64 full blocks + one final block.
inline void gen_element(uint j, uint h, ulong* limb) {
  ulong st[8];
  blake2b_init(st, 32);
  ulong m[16];
  // word 0 = bytes j BE4 || h BE4 (as little-endian word)
  ulong w0 = (ulong)bswap32(j) | ((ulong)bswap32(h) << 32);
  for (int b = 0; b < 64; b++) {
    for (int k = 0; k < 16; k++) {
      uint w = (uint)(b * 16 + k);
      m[k] = w == 0 ? w0 : bswap64((ulong)(w - 1));
    }
    blake2b_compress(st, m, (ulong)(b + 1) * 128, 0);
  }
  m[0] = bswap64(1023UL);
  for (int k = 1; k < 16; k++) m[k] = 0;
  blake2b_compress(st, m, 8200, 1);
  digest_to_limbs(st, limb);
}

inline ulong4 tbl_load(__global const ulong4* t0, __global const ulong4* t1, __global const ulong4* t2,
                       __global const ulong4* t3, uint chunk, uint idx) {
  uint c = idx / chunk, o = idx % chunk;
  if (c == 0) return t0[o];
  if (c == 1) return t1[o];
  if (c == 2) return t2[o];
  return t3[o];
}

__kernel void ergo_build_table(__global ulong4* t0, __global ulong4* t1, __global ulong4* t2, __global ulong4* t3,
                               uint chunk, uint start, uint n, uint height) {
  uint j = start + (uint)get_global_id(0);
  if (j >= n) return;
  ulong l[4];
  gen_element(j, height, l);
  ulong4 v = (ulong4)(l[0], l[1], l[2], l[3]);
  uint c = j / chunk, o = j % chunk;
  if (c == 0) t0[o] = v;
  else if (c == 1) t1[o] = v;
  else if (c == 2) t2[o] = v;
  else t3[o] = v;
}

// msg: 4 LE words of the 32-byte message. nonce: big-endian u64 value.
inline void ergo_hit(__global const ulong4* t0, __global const ulong4* t1, __global const ulong4* t2,
                     __global const ulong4* t3, uint chunk, __constant ulong* msg, ulong nonce, uint n, ulong* hit) {
  ulong m[16];
  ulong st[8];
  ulong nonce_le = bswap64(nonce);  // nonce bytes as they appear in memory
  // 1) i = blake2b256(msg || nonce)[24..32] mod N
  for (int k = 0; k < 4; k++) m[k] = msg[k];
  m[4] = nonce_le;
  for (int k = 5; k < 16; k++) m[k] = 0;
  blake2b_init(st, 32);
  blake2b_compress(st, m, 40, 1);
  uint i = (uint)(bswap64(st[3]) % (ulong)n);

  // 2) seed = elem(i)[31 bytes BE] || msg || nonce  (71 bytes)
  ulong4 e = tbl_load(t0, t1, t2, t3, chunk, i);
  uchar b[72];
  ulong el[4] = {e.s0, e.s1, e.s2, e.s3};
  for (int k = 0; k < 31; k++) b[k] = (uchar)(el[(30 - k) / 8] >> (8 * ((30 - k) % 8)));
  for (int k = 0; k < 32; k++) b[31 + k] = (uchar)(msg[k / 8] >> (8 * (k % 8)));
  for (int k = 0; k < 8; k++) b[63 + k] = (uchar)(nonce >> (56 - 8 * k));
  b[71] = 0;
  for (int k = 0; k < 9; k++) {
    ulong w = 0;
    for (int q = 0; q < 8; q++) w |= (ulong)b[8 * k + q] << (8 * q);
    m[k] = w;
  }
  for (int k = 9; k < 16; k++) m[k] = 0;
  blake2b_init(st, 32);
  blake2b_compress(st, m, 71, 1);

  // 3) indexes from the extended hash; 4) f = sum of table entries
  uchar hb[35];
  for (int k = 0; k < 32; k++) hb[k] = (uchar)(st[k / 8] >> (8 * (k % 8)));
  hb[32] = hb[0]; hb[33] = hb[1]; hb[34] = hb[2];
  ulong f0 = 0, f1 = 0, f2 = 0, f3 = 0;
  for (int k = 0; k < 32; k++) {
    uint idx = ((uint)hb[k] << 24 | (uint)hb[k + 1] << 16 | (uint)hb[k + 2] << 8 | (uint)hb[k + 3]) % n;
    ulong4 v = tbl_load(t0, t1, t2, t3, chunk, idx);
    ulong s, c;
    s = f0 + v.s0; c = s < f0; f0 = s;
    s = f1 + v.s1; ulong c1 = s < f1; s += c; c1 |= s < c; f1 = s; c = c1;
    s = f2 + v.s2; c1 = s < f2; s += c; c1 |= s < c; f2 = s; c = c1;
    f3 = f3 + v.s3 + c;  // 248-bit values * 32 < 2^256: no overflow
  }
  // 5) hit = blake2b256(f as 32-byte big-endian)
  m[0] = bswap64(f3); m[1] = bswap64(f2); m[2] = bswap64(f1); m[3] = bswap64(f0);
  for (int k = 4; k < 16; k++) m[k] = 0;
  blake2b_init(st, 32);
  blake2b_compress(st, m, 32, 1);
  for (int k = 0; k < 4; k++) hit[k] = st[k];
}

__kernel void ergo_search(__global const ulong4* t0, __global const ulong4* t1, __global const ulong4* t2,
                          __global const ulong4* t3, uint chunk, __constant ulong* msg, ulong nonce_base, uint n,
                          ulong target_top, __global uint* results) {
  ulong nonce = nonce_base + get_global_id(0);
  ulong hit[4];
  ergo_hit(t0, t1, t2, t3, chunk, msg, nonce, n, hit);
  if (bswap64(hit[0]) <= target_top) {
    uint slot = atomic_inc(&results[0]);
    if (slot < 32) {
      results[2 + 2 * slot] = (uint)nonce;
      results[3 + 2 * slot] = (uint)(nonce >> 32);
    }
  }
}

__kernel void ergo_hit_dbg(__global const ulong4* t0, __global const ulong4* t1, __global const ulong4* t2,
                           __global const ulong4* t3, uint chunk, __constant ulong* msg, ulong nonce_base, uint n,
                           __global ulong* out) {
  ulong hit[4];
  ergo_hit(t0, t1, t2, t3, chunk, msg, nonce_base + get_global_id(0), n, hit);
  for (int k = 0; k < 4; k++) out[get_global_id(0) * 4 + k] = hit[k];
}
