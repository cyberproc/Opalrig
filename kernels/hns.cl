// Handshake (HNS): BLAKE2b-512 + SHA3-256 + BLAKE2b-256 over the 128-byte
// preheader (hsd lib/primitives/abstractblock.js shareHash/powHash):
//
//   left  = blake2b512(prehead)
//   right = sha3_256(prehead || pad8)
//   hash  = blake2b256(left || pad32 || right) ^ mask
//
// prehead = nonce(4) | time(8) | pad20 | prevBlock | treeRoot | commitHash.
// Only the first 4 bytes (the nonce) change per work item.
#include "blake2b.h"

__constant ulong KECCAK_RC[24] = {
    0x0000000000000001UL, 0x0000000000008082UL, 0x800000000000808aUL, 0x8000000080008000UL,
    0x000000000000808bUL, 0x0000000080000001UL, 0x8000000080008081UL, 0x8000000000008009UL,
    0x000000000000008aUL, 0x0000000000000088UL, 0x0000000080008009UL, 0x000000008000000aUL,
    0x000000008000808bUL, 0x800000000000008bUL, 0x8000000000008089UL, 0x8000000000008003UL,
    0x8000000000008002UL, 0x8000000000000080UL, 0x000000000000800aUL, 0x800000008000000aUL,
    0x8000000080008081UL, 0x8000000000008080UL, 0x0000000080000001UL, 0x8000000080008008UL};

inline void keccakf(ulong* a) {
  for (int r = 0; r < 24; r++) {
    ulong c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
    ulong c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
    ulong c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
    ulong c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
    ulong c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];
    ulong d0 = c4 ^ rotate(c1, 1UL), d1 = c0 ^ rotate(c2, 1UL), d2 = c1 ^ rotate(c3, 1UL);
    ulong d3 = c2 ^ rotate(c4, 1UL), d4 = c3 ^ rotate(c0, 1UL);
    for (int y = 0; y < 25; y += 5) { a[y] ^= d0; a[y + 1] ^= d1; a[y + 2] ^= d2; a[y + 3] ^= d3; a[y + 4] ^= d4; }
    // rho + pi
    ulong t = a[1], u;
    u = a[10]; a[10] = rotate(t, 1UL);  t = u;
    u = a[7];  a[7]  = rotate(t, 3UL);  t = u;
    u = a[11]; a[11] = rotate(t, 6UL);  t = u;
    u = a[17]; a[17] = rotate(t, 10UL); t = u;
    u = a[18]; a[18] = rotate(t, 15UL); t = u;
    u = a[3];  a[3]  = rotate(t, 21UL); t = u;
    u = a[5];  a[5]  = rotate(t, 28UL); t = u;
    u = a[16]; a[16] = rotate(t, 36UL); t = u;
    u = a[8];  a[8]  = rotate(t, 45UL); t = u;
    u = a[21]; a[21] = rotate(t, 55UL); t = u;
    u = a[24]; a[24] = rotate(t, 2UL);  t = u;
    u = a[4];  a[4]  = rotate(t, 14UL); t = u;
    u = a[15]; a[15] = rotate(t, 27UL); t = u;
    u = a[23]; a[23] = rotate(t, 41UL); t = u;
    u = a[19]; a[19] = rotate(t, 56UL); t = u;
    u = a[13]; a[13] = rotate(t, 8UL);  t = u;
    u = a[12]; a[12] = rotate(t, 25UL); t = u;
    u = a[2];  a[2]  = rotate(t, 43UL); t = u;
    u = a[20]; a[20] = rotate(t, 62UL); t = u;
    u = a[14]; a[14] = rotate(t, 18UL); t = u;
    u = a[22]; a[22] = rotate(t, 39UL); t = u;
    u = a[9];  a[9]  = rotate(t, 61UL); t = u;
    u = a[6];  a[6]  = rotate(t, 20UL); t = u;
    a[1] = rotate(t, 44UL);
    // chi
    for (int y = 0; y < 25; y += 5) {
      ulong b0 = a[y], b1 = a[y + 1], b2 = a[y + 2], b3 = a[y + 3], b4 = a[y + 4];
      a[y] = b0 ^ (~b1 & b2);
      a[y + 1] = b1 ^ (~b2 & b3);
      a[y + 2] = b2 ^ (~b3 & b4);
      a[y + 3] = b3 ^ (~b4 & b0);
      a[y + 4] = b4 ^ (~b0 & b1);
    }
    a[0] ^= KECCAK_RC[r];
  }
}

// head: 16 words of the preheader (word 0 low half = nonce, overwritten)
// pads: [0] = pad8 as one word, [1..4] = pad32 as 4 words
// mask: 4 words XORed into the result
inline void hns_hash(__constant ulong* head, __constant ulong* pads, __constant ulong* mask, uint nonce, ulong* out4) {
  ulong m[16];
  for (int i = 0; i < 16; i++) m[i] = head[i];
  m[0] = (m[0] & 0xFFFFFFFF00000000UL) | (ulong)nonce;

  ulong h[8];
  blake2b_init(h, 64);
  blake2b_compress(h, m, 128, 1);  // left = h[0..7]

  ulong a[25];
  for (int i = 0; i < 16; i++) a[i] = m[i];
  a[16] = pads[0];
  for (int i = 17; i < 25; i++) a[i] = 0;
  keccakf(a);
  a[0] ^= 0x06UL;
  a[16] ^= 0x8000000000000000UL;
  keccakf(a);  // right = a[0..3]

  ulong m2[16];
  for (int i = 0; i < 8; i++) m2[i] = h[i];
  for (int i = 0; i < 4; i++) m2[8 + i] = pads[1 + i];
  for (int i = 0; i < 4; i++) m2[12 + i] = a[i];
  ulong g[8];
  blake2b_init(g, 32);
  blake2b_compress(g, m2, 128, 1);
  for (int i = 0; i < 4; i++) out4[i] = g[i] ^ mask[i];
}

inline ulong bswap64(ulong x) {
  x = ((x & 0x00FF00FF00FF00FFUL) << 8) | ((x >> 8) & 0x00FF00FF00FF00FFUL);
  x = ((x & 0x0000FFFF0000FFFFUL) << 16) | ((x >> 16) & 0x0000FFFF0000FFFFUL);
  return (x << 32) | (x >> 32);
}

// target_top: the most significant 64 bits of the big-endian share target.
__kernel void hns_search(__constant ulong* head, __constant ulong* pads, __constant ulong* mask, uint start,
                         ulong target_top, __global uint* results) {
  uint nonce = start + (uint)get_global_id(0);
  ulong h[4];
  hns_hash(head, pads, mask, nonce, h);
  if (bswap64(h[0]) <= target_top) {
    uint slot = atomic_inc(&results[0]);
    if (slot < 32) results[1 + slot] = nonce;
  }
}

__kernel void hns_hash_dbg(__constant ulong* head, __constant ulong* pads, __constant ulong* mask, uint start,
                           __global ulong* out) {
  uint nonce = start + (uint)get_global_id(0);
  ulong h[4];
  hns_hash(head, pads, mask, nonce, h);
  for (int i = 0; i < 4; i++) out[get_global_id(0) * 4 + i] = h[i];
}
