#pragma once
// Reference (CPU) hash implementations. These are the ground truth that
// every GPU kernel is validated against, and they re-verify every share
// before it is submitted.
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace opal {

// ---- BLAKE2b (RFC 7693), unkeyed, variable output length 1..64 -----------
struct Blake2b {
  explicit Blake2b(size_t outlen = 32);
  void update(const void* data, size_t len);
  void final(uint8_t* out);

 private:
  uint64_t h_[8];
  uint64_t t_[2] = {0, 0};
  uint8_t buf_[128];
  size_t buflen_ = 0;
  size_t outlen_;
  void compress(bool last);
};
void blake2b(uint8_t* out, size_t outlen, const void* in, size_t inlen);

// ---- SHA3-256 (FIPS 202) --------------------------------------------------
void keccakf1600(uint64_t st[25]);
void sha3_256(uint8_t out[32], const void* in, size_t inlen);

// ---- BLAKE3 ---------------------------------------------------------------
using Digest32 = std::array<uint8_t, 32>;
namespace blake3 {
constexpr size_t CHUNK_LEN = 1024;
constexpr uint32_t CHUNK_START = 1, CHUNK_END = 2, PARENT = 4, ROOT = 8, KEYED_HASH = 16, DERIVE_KEY_CONTEXT = 32,
                   DERIVE_KEY_MATERIAL = 64;
extern const uint32_t IV[8];
void compress(const uint32_t cv[8], const uint8_t block[64], uint32_t block_len, uint64_t counter, uint32_t flags,
              uint32_t out[16]);
// Chaining value of one (<= 1024 byte) chunk at position `index` (non-root).
void chunk_cv(const uint32_t key_words[8], uint32_t base_flags, const uint8_t* chunk, size_t len, uint64_t index,
              uint32_t out[8]);
void parent_cv(const uint32_t key_words[8], uint32_t base_flags, const uint32_t l[8], const uint32_t r[8], bool root,
               uint32_t out[8]);
void key_words(const uint8_t key[32], uint32_t out[8]);
void words_to_bytes(const uint32_t w[8], uint8_t out[32]);
}  // namespace blake3
// Standard BLAKE3 (32-byte output). key == nullptr => unkeyed hash mode.
Digest32 blake3_hash(const void* in, size_t len, const uint8_t* key = nullptr);
// Multi-threaded variant for large buffers (matrix commitments); same result.
Digest32 blake3_hash_parallel(const void* in, size_t len, const uint8_t* key, int threads);

// ---- Poseidon2 over Goldilocks (Quantus QPoW parameters) ------------------
namespace poseidon2 {
constexpr uint64_t P = 0xFFFFFFFF00000001ULL;
constexpr int WIDTH = 12, RATE = 8, INTERNAL_ROUNDS = 22, HALF_EXTERNAL = 4;
extern const uint64_t INTERNAL_RC[INTERNAL_ROUNDS];
extern const uint64_t DIAG[WIDTH];
extern const uint64_t EXT_INIT_RC[HALF_EXTERNAL][WIDTH];
extern const uint64_t EXT_TERM_RC[HALF_EXTERNAL][WIDTH];
uint64_t add(uint64_t a, uint64_t b);
uint64_t mul(uint64_t a, uint64_t b);
void permute(uint64_t st[WIDTH]);
// qp_poseidon_core::hash_squeeze_twice: absorbs bytes 4-per-felt with the
// injective terminator, pads with ONE then zeros, then squeezes 2x32 bytes.
std::array<uint8_t, 64> hash_squeeze_twice(const uint8_t* in, size_t len);
std::array<uint8_t, 32> hash_bytes(const uint8_t* in, size_t len);
}  // namespace poseidon2

}  // namespace opal
