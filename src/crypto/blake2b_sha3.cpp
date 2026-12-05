#include <cstring>

#include "crypto/hashes.h"

namespace opal {

static const uint64_t B2B_IV[8] = {0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL,
                                   0xa54ff53a5f1d36f1ULL, 0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
                                   0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};
static const uint8_t B2B_SIGMA[12][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4}, {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13}, {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11}, {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5}, {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3}};

static inline uint64_t rotr64(uint64_t x, int n) { return (x >> n) | (x << (64 - n)); }
static inline uint64_t ld64(const uint8_t* p) {
  uint64_t v;
  std::memcpy(&v, p, 8);
  return v;  // little-endian hosts only (x86/ARM), checked in tests
}

Blake2b::Blake2b(size_t outlen) : outlen_(outlen) {
  for (int i = 0; i < 8; i++) h_[i] = B2B_IV[i];
  h_[0] ^= 0x01010000ULL ^ outlen;
}

void Blake2b::compress(bool last) {
  uint64_t v[16], m[16];
  for (int i = 0; i < 8; i++) { v[i] = h_[i]; v[i + 8] = B2B_IV[i]; }
  v[12] ^= t_[0];
  v[13] ^= t_[1];
  if (last) v[14] = ~v[14];
  for (int i = 0; i < 16; i++) m[i] = ld64(buf_ + 8 * i);
#define G(a, b, c, d, x, y)              \
  v[a] = v[a] + v[b] + x;                \
  v[d] = rotr64(v[d] ^ v[a], 32);        \
  v[c] = v[c] + v[d];                    \
  v[b] = rotr64(v[b] ^ v[c], 24);        \
  v[a] = v[a] + v[b] + y;                \
  v[d] = rotr64(v[d] ^ v[a], 16);        \
  v[c] = v[c] + v[d];                    \
  v[b] = rotr64(v[b] ^ v[c], 63);
  for (int r = 0; r < 12; r++) {
    const uint8_t* s = B2B_SIGMA[r];
    G(0, 4, 8, 12, m[s[0]], m[s[1]]);
    G(1, 5, 9, 13, m[s[2]], m[s[3]]);
    G(2, 6, 10, 14, m[s[4]], m[s[5]]);
    G(3, 7, 11, 15, m[s[6]], m[s[7]]);
    G(0, 5, 10, 15, m[s[8]], m[s[9]]);
    G(1, 6, 11, 12, m[s[10]], m[s[11]]);
    G(2, 7, 8, 13, m[s[12]], m[s[13]]);
    G(3, 4, 9, 14, m[s[14]], m[s[15]]);
  }
#undef G
  for (int i = 0; i < 8; i++) h_[i] ^= v[i] ^ v[i + 8];
}

void Blake2b::update(const void* data, size_t len) {
  const uint8_t* in = (const uint8_t*)data;
  while (len > 0) {
    if (buflen_ == 128) {  // only compress once we know more data follows
      t_[0] += 128;
      if (t_[0] < 128) t_[1]++;
      compress(false);
      buflen_ = 0;
    }
    size_t take = 128 - buflen_;
    if (take > len) take = len;
    std::memcpy(buf_ + buflen_, in, take);
    buflen_ += take;
    in += take;
    len -= take;
  }
}

void Blake2b::final(uint8_t* out) {
  t_[0] += buflen_;
  if (t_[0] < buflen_) t_[1]++;
  std::memset(buf_ + buflen_, 0, 128 - buflen_);
  compress(true);
  uint8_t full[64];
  std::memcpy(full, h_, 64);
  std::memcpy(out, full, outlen_);
}

void blake2b(uint8_t* out, size_t outlen, const void* in, size_t inlen) {
  Blake2b b(outlen);
  b.update(in, inlen);
  b.final(out);
}

// ---------------------------------------------------------------------------
static const uint64_t KECCAK_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};
static const int KECCAK_ROT[25] = {0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14};

static inline uint64_t rotl64(uint64_t x, int n) { return n ? (x << n) | (x >> (64 - n)) : x; }

void keccakf1600(uint64_t a[25]) {
  for (int r = 0; r < 24; r++) {
    uint64_t c[5], d[5], b[25];
    for (int x = 0; x < 5; x++) c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
    for (int x = 0; x < 5; x++) d[x] = c[(x + 4) % 5] ^ rotl64(c[(x + 1) % 5], 1);
    for (int i = 0; i < 25; i++) a[i] ^= d[i % 5];
    for (int x = 0; x < 5; x++)
      for (int y = 0; y < 5; y++) b[y + 5 * ((2 * x + 3 * y) % 5)] = rotl64(a[x + 5 * y], KECCAK_ROT[x + 5 * y]);
    for (int x = 0; x < 5; x++)
      for (int y = 0; y < 5; y++) a[x + 5 * y] = b[x + 5 * y] ^ (~b[(x + 1) % 5 + 5 * y] & b[(x + 2) % 5 + 5 * y]);
    a[0] ^= KECCAK_RC[r];
  }
}

void sha3_256(uint8_t out[32], const void* in, size_t inlen) {
  const size_t rate = 136;
  uint64_t st[25] = {0};
  const uint8_t* p = (const uint8_t*)in;
  while (inlen >= rate) {
    for (size_t i = 0; i < rate / 8; i++) st[i] ^= ld64(p + 8 * i);
    keccakf1600(st);
    p += rate;
    inlen -= rate;
  }
  uint8_t block[136] = {0};
  std::memcpy(block, p, inlen);
  block[inlen] ^= 0x06;
  block[rate - 1] ^= 0x80;
  for (size_t i = 0; i < rate / 8; i++) st[i] ^= ld64(block + 8 * i);
  keccakf1600(st);
  std::memcpy(out, st, 32);
}

}  // namespace opal
