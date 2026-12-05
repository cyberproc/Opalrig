#include <cstring>
#include <thread>
#include <vector>

#include "core/util.h"
#include "crypto/hashes.h"

namespace opal {
namespace blake3 {

const uint32_t IV[8] = {0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19};
static const uint8_t MSG_PERM[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};

static inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static inline void g(uint32_t* s, int a, int b, int c, int d, uint32_t x, uint32_t y) {
  s[a] = s[a] + s[b] + x;
  s[d] = rotr32(s[d] ^ s[a], 16);
  s[c] = s[c] + s[d];
  s[b] = rotr32(s[b] ^ s[c], 12);
  s[a] = s[a] + s[b] + y;
  s[d] = rotr32(s[d] ^ s[a], 8);
  s[c] = s[c] + s[d];
  s[b] = rotr32(s[b] ^ s[c], 7);
}

void compress(const uint32_t cv[8], const uint8_t block[64], uint32_t block_len, uint64_t counter, uint32_t flags,
              uint32_t out[16]) {
  uint32_t m[16], s[16];
  for (int i = 0; i < 16; i++) m[i] = load_le32(block + 4 * i);
  for (int i = 0; i < 8; i++) s[i] = cv[i];
  s[8] = IV[0]; s[9] = IV[1]; s[10] = IV[2]; s[11] = IV[3];
  s[12] = (uint32_t)counter;
  s[13] = (uint32_t)(counter >> 32);
  s[14] = block_len;
  s[15] = flags;
  for (int r = 0; r < 7; r++) {
    g(s, 0, 4, 8, 12, m[0], m[1]);
    g(s, 1, 5, 9, 13, m[2], m[3]);
    g(s, 2, 6, 10, 14, m[4], m[5]);
    g(s, 3, 7, 11, 15, m[6], m[7]);
    g(s, 0, 5, 10, 15, m[8], m[9]);
    g(s, 1, 6, 11, 12, m[10], m[11]);
    g(s, 2, 7, 8, 13, m[12], m[13]);
    g(s, 3, 4, 9, 14, m[14], m[15]);
    if (r < 6) {
      uint32_t t[16];
      for (int i = 0; i < 16; i++) t[i] = m[MSG_PERM[i]];
      std::memcpy(m, t, sizeof t);
    }
  }
  for (int i = 0; i < 8; i++) {
    out[i] = s[i] ^ s[i + 8];
    out[i + 8] = s[i + 8] ^ cv[i];
  }
}

// Processes a chunk; returns the last block's compression inputs so the
// caller can finish it with or without the ROOT flag.
struct ChunkTail {
  uint32_t cv[8];
  uint8_t block[64];
  uint32_t len;
  uint32_t flags;
};
static ChunkTail chunk_tail(const uint32_t kw[8], uint32_t base, const uint8_t* p, size_t len, uint64_t index) {
  ChunkTail t;
  std::memcpy(t.cv, kw, 32);
  size_t nblocks = len == 0 ? 1 : (len + 63) / 64;
  for (size_t b = 0; b < nblocks; b++) {
    uint32_t flags = base | (b == 0 ? CHUNK_START : 0);
    size_t off = b * 64;
    size_t bl = len - off < 64 ? len - off : 64;
    if (len == 0) bl = 0;
    if (b + 1 == nblocks) {
      std::memset(t.block, 0, 64);
      if (bl) std::memcpy(t.block, p + off, bl);
      t.len = (uint32_t)bl;
      t.flags = flags | CHUNK_END;
      return t;
    }
    uint32_t out[16];
    compress(t.cv, p + off, 64, index, flags, out);
    std::memcpy(t.cv, out, 32);
  }
  return t;  // unreachable
}

void chunk_cv(const uint32_t kw[8], uint32_t base, const uint8_t* p, size_t len, uint64_t index, uint32_t out8[8]) {
  ChunkTail t = chunk_tail(kw, base, p, len, index);
  uint32_t out[16];
  compress(t.cv, t.block, t.len, index, t.flags, out);
  std::memcpy(out8, out, 32);
}

void parent_cv(const uint32_t kw[8], uint32_t base, const uint32_t l[8], const uint32_t r[8], bool root,
               uint32_t out8[8]) {
  uint8_t block[64];
  for (int i = 0; i < 8; i++) {
    store_le32(block + 4 * i, l[i]);
    store_le32(block + 32 + 4 * i, r[i]);
  }
  uint32_t out[16];
  compress(kw, block, 64, 0, base | PARENT | (root ? ROOT : 0), out);
  std::memcpy(out8, out, 32);
}

void key_words(const uint8_t key[32], uint32_t out[8]) {
  for (int i = 0; i < 8; i++) out[i] = load_le32(key + 4 * i);
}
void words_to_bytes(const uint32_t w[8], uint8_t out[32]) {
  for (int i = 0; i < 8; i++) store_le32(out + 4 * i, w[i]);
}

}  // namespace blake3

using namespace blake3;

static Digest32 finish_tree(const uint32_t kw[8], uint32_t base, std::vector<std::array<uint32_t, 8>>& layer) {
  // Pairwise reduction with the odd node carried up: identical to BLAKE3's
  // left-balanced tree (the property Pearl's Merkle commitments rely on).
  while (layer.size() > 2) {
    std::vector<std::array<uint32_t, 8>> next((layer.size() + 1) / 2);
    for (size_t i = 0; i + 1 < layer.size(); i += 2) parent_cv(kw, base, layer[i].data(), layer[i + 1].data(), false, next[i / 2].data());
    if (layer.size() % 2) next.back() = layer.back();
    layer.swap(next);
  }
  uint32_t root[8];
  parent_cv(kw, base, layer[0].data(), layer[1].data(), true, root);
  Digest32 d;
  words_to_bytes(root, d.data());
  return d;
}

static Digest32 blake3_impl(const void* in, size_t len, const uint8_t* key, int threads) {
  uint32_t kw[8];
  uint32_t base = 0;
  if (key) {
    key_words(key, kw);
    base = KEYED_HASH;
  } else {
    std::memcpy(kw, IV, 32);
  }
  const uint8_t* p = (const uint8_t*)in;
  if (len <= CHUNK_LEN) {
    ChunkTail t = chunk_tail(kw, base, p, len, 0);
    uint32_t out[16];
    compress(t.cv, t.block, t.len, 0, t.flags | ROOT, out);
    Digest32 d;
    words_to_bytes(out, d.data());
    return d;
  }
  size_t n = (len + CHUNK_LEN - 1) / CHUNK_LEN;
  std::vector<std::array<uint32_t, 8>> layer(n);
  auto work = [&](size_t from, size_t to) {
    for (size_t i = from; i < to; i++) {
      size_t off = i * CHUNK_LEN;
      size_t cl = len - off < CHUNK_LEN ? len - off : CHUNK_LEN;
      chunk_cv(kw, base, p + off, cl, i, layer[i].data());
    }
  };
  if (threads <= 1 || n < 64) {
    work(0, n);
  } else {
    std::vector<std::thread> ts;
    size_t per = (n + threads - 1) / threads;
    for (int t = 0; t < threads; t++) {
      size_t a = t * per, b = a + per < n ? a + per : n;
      if (a < b) ts.emplace_back(work, a, b);
    }
    for (auto& t : ts) t.join();
  }
  return finish_tree(kw, base, layer);
}

Digest32 blake3_hash(const void* in, size_t len, const uint8_t* key) { return blake3_impl(in, len, key, 1); }
Digest32 blake3_hash_parallel(const void* in, size_t len, const uint8_t* key, int threads) {
  return blake3_impl(in, len, key, threads);
}

}  // namespace opal
