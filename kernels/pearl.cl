// Pearl (PRL) proof-of-useful-work: noisy int7 GEMM with an embedded
// jackpot transcript (pearl-research-labs/pearl zk-pow/src/v2/mine.rs).
//
// Mining configuration (production miner-base settings):
//   rank r = RANK (128), rows_pattern = [0, 8], cols_pattern = 64 columns
//   {0,1,8,9,...,248,249} with period 256.
// A jackpot tile is rows {i, i+8} (i % 16 < 8) x columns off + pattern
// (off % 256 in {0,2,4,6}): 2 x 64 = 128 outputs. For every completed
// r-wide slice of the k dimension (index c) the running int32 dot products
// of the tile are XOR-folded and mixed into
//     jackpot[c % 16] = rotl(jackpot[c % 16], 13) ^ xor_fold
// and finally  hash = blake3_keyed(jackpot as 64 LE bytes, key = a_noise_seed)
// wins when  hash (LE U256) <= bound.
//
// Work-group = 256 threads computing a 16 x 256 output block, which contains
// exactly 32 complete tiles (8 row offsets x 4 column offsets).
#ifndef RANK
#define RANK 128
#endif
#define ROWS 16
#define COLS 256

#if defined(__opencl_c_integer_dot_product_input_4x8bit_packed)
#define DOT4(a, b) dot_4x8packed_ss_int((a), (b))
#else
inline int dot4_sw(uint a, uint b) {
  int4 x = convert_int4(as_char4(a));
  int4 y = convert_int4(as_char4(b));
  return x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
}
#define DOT4(a, b) dot4_sw((a), (b))
#endif

__constant uint B3_IV[8] = {0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19};
__constant uchar B3_PERM[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};

#define B3G(a, b, c, d, x, y)        \
  s[a] = s[a] + s[b] + (x);          \
  s[d] = rotate(s[d] ^ s[a], 16u);   \
  s[c] = s[c] + s[d];                \
  s[b] = rotate(s[b] ^ s[c], 20u);   \
  s[a] = s[a] + s[b] + (y);          \
  s[d] = rotate(s[d] ^ s[a], 24u);   \
  s[c] = s[c] + s[d];                \
  s[b] = rotate(s[b] ^ s[c], 25u);

// Keyed BLAKE3 of exactly one 64-byte message (single chunk, single block).
inline void blake3_keyed_64(__constant uint* key, const uint* msg, uint* out) {
  uint m[16], s[16];
  for (int i = 0; i < 16; i++) m[i] = msg[i];
  for (int i = 0; i < 8; i++) s[i] = key[i];
  s[8] = B3_IV[0]; s[9] = B3_IV[1]; s[10] = B3_IV[2]; s[11] = B3_IV[3];
  s[12] = 0; s[13] = 0; s[14] = 64;
  s[15] = 1 | 2 | 8 | 16;  // CHUNK_START | CHUNK_END | ROOT | KEYED_HASH
  for (int r = 0; r < 7; r++) {
    B3G(0, 4, 8, 12, m[0], m[1]);
    B3G(1, 5, 9, 13, m[2], m[3]);
    B3G(2, 6, 10, 14, m[4], m[5]);
    B3G(3, 7, 11, 15, m[6], m[7]);
    B3G(0, 5, 10, 15, m[8], m[9]);
    B3G(1, 6, 11, 12, m[10], m[11]);
    B3G(2, 7, 8, 13, m[12], m[13]);
    B3G(3, 4, 9, 14, m[14], m[15]);
    if (r < 6) {
      uint t[16];
      for (int i = 0; i < 16; i++) t[i] = m[B3_PERM[i]];
      for (int i = 0; i < 16; i++) m[i] = t[i];
    }
  }
  for (int i = 0; i < 8; i++) out[i] = s[i] ^ s[i + 8];
}

// A : m x k int8 row-major (noised), read as uints (4 consecutive k values).
// BI: noised B^T interleaved for coalesced loads: BI[q * n + col] holds
//     B^T[col][4q .. 4q+3] (q = 0 .. k/4-1).
// results: [0] = count, then pairs (group id, tile id).
// dbg != 0: write every tile hash to dbg_out[(group * 32 + tile) * 8 + i].
__kernel __attribute__((reqd_work_group_size(256, 1, 1))) void pearl_search(
    __global const uint* A, __global const uint* BI, uint n, uint k, uint col_blocks, uint row_block0, __constant uint* key,
    __constant uint* bound, __global uint* results, uint dbg, __global uint* dbg_out) {
  __local uint As[ROWS * RANK / 4];
  __local uint xr[32];
  __local uint jp[32 * 16];

  const uint t = get_local_id(0);
  const uint g = get_group_id(0);
  const uint row_block = row_block0 + g / col_blocks;
  const uint col_block = g % col_blocks;
  const uint kw = k / 4;  // row length in uints
  const uint nchunks = k / RANK;

  __global const uint* bcol = BI + col_block * COLS + t;
  __global const uint* arows = A + (size_t)(row_block * ROWS) * kw;

  int acc[ROWS];
  for (int r = 0; r < ROWS; r++) acc[r] = 0;
  if (t < 32) xr[t] = 0;
  for (uint i = t; i < 32 * 16; i += 256) jp[i] = 0;

  const uint ct = (t % 8) / 2;  // which of the 4 column tiles this column belongs to

  for (uint ch = 0; ch < nchunks; ch++) {
    barrier(CLK_LOCAL_MEM_FENCE);
    // stage the 16 x RANK slice of A in local memory
    for (uint i = t; i < ROWS * RANK / 4; i += 256) {
      uint r = i / (RANK / 4), c = i % (RANK / 4);
      As[i] = arows[(size_t)r * kw + ch * (RANK / 4) + c];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    __global const uint* bp = bcol + (size_t)ch * (RANK / 4) * n;
    for (uint q = 0; q < RANK / 4; q += 4) {
      uint4 b = (uint4)(bp[(size_t)q * n], bp[(size_t)(q + 1) * n], bp[(size_t)(q + 2) * n], bp[(size_t)(q + 3) * n]);
      for (int r = 0; r < ROWS; r++) {
        __local const uint* ap = As + r * (RANK / 4) + q;
        acc[r] += DOT4(ap[0], b.x) + DOT4(ap[1], b.y) + DOT4(ap[2], b.z) + DOT4(ap[3], b.w);
      }
    }
    // fold the 2 x 64 tiles: rows {r0, r0+8}, columns of tile ct
    for (int r0 = 0; r0 < 8; r0++) atomic_xor(&xr[r0 * 4 + ct], (uint)(acc[r0] ^ acc[r0 + 8]));
    barrier(CLK_LOCAL_MEM_FENCE);
    if (t < 32) {
      uint slot = t * 16 + (ch % 16);
      jp[slot] = rotate(jp[slot], 13u) ^ xr[t];
      xr[t] = 0;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (t < 32) {
    uint msg[16], h[8];
    for (int i = 0; i < 16; i++) msg[i] = jp[t * 16 + i];
    blake3_keyed_64(key, msg, h);
    if (dbg)
      for (int i = 0; i < 8; i++) dbg_out[((size_t)g * 32 + t) * 8 + i] = h[i];
    // little-endian 256-bit compare: h <= bound
    int le = 1;
    for (int i = 7; i >= 0; i--) {
      if (h[i] < bound[i]) { le = 1; break; }
      if (h[i] > bound[i]) { le = 0; break; }
    }
    if (le) {
      uint slot = atomic_inc(&results[0]);
      if (slot < 32) {
        results[1 + 2 * slot] = row_block * col_blocks + col_block;
        results[2 + 2 * slot] = t;
      }
    }
  }
}
