// Poseidon2 over the Goldilocks field with the exact parameters used by
// Quantus Network's qp-poseidon-core 3.x (width 12, rate 8, 8 external +
// 22 internal rounds, x^7 S-box). Constants copied from
// github.com/Quantus-Network/qp-poseidon/src/poseidon2.rs.
#include <cstring>

#include "crypto/hashes.h"

namespace opal {
namespace poseidon2 {

const uint64_t INTERNAL_RC[22] = {
    0x97f7798a784ad863ULL,
    0xd1d2bf082f60d4f0ULL,
    0x69a377a79f9ad206ULL,
    0xa9d06906a3858e24ULL,
    0x295275001eede5b5ULL,
    0x5874e441117bd746ULL,
    0x8a084bbba8ed86ccULL,
    0x3defd7645cde6425ULL,
    0x3998cfe6871cc137ULL,
    0x3e52ef8bca48314aULL,
    0x964a209f85dc9eccULL,
    0x3fcc9ee82cc4577eULL,
    0x8e79b4a5d0096d6dULL,
    0x8492362ad2392556ULL,
    0xee72f470262574d6ULL,
    0x1e0e18496da2444aULL,
    0x0f3a74bf215eaac6ULL,
    0x1b061b76a1c0ded3ULL,
    0x192c42d86803d7a6ULL,
    0xf6d49ff997ae0260ULL,
    0x3ec372e7a0fa3786ULL,
    0x5538cdf4f23445d3ULL};

const uint64_t DIAG[12] = {
    0xc3b6c08e23ba9300ULL,
    0xd84b5de94a324fb6ULL,
    0x0d0c371c5b35b84fULL,
    0x7964f570e7188037ULL,
    0x5daf18bbd996604bULL,
    0x6743bc47b9595257ULL,
    0x5528b9362c59bb70ULL,
    0xac45e25b7127b68bULL,
    0xa2077d7dfbb606b5ULL,
    0xf3faac6faee378aeULL,
    0x0c6388b51545e883ULL,
    0xd27dbb6944917b60ULL};

const uint64_t EXT_INIT_RC[HALF_EXTERNAL][WIDTH] = {
    {0xc002e770975b1607ULL, 0xbca51a8dfe14593aULL, 0x72938dfbe774f7f9ULL, 0xe4f2fe29e03234acULL, 0xd5e0ba2f541b6449ULL, 0xec33b868f3cc46c1ULL, 0x486dcb55419d475aULL, 0x6c1cb2a358cc24f1ULL, 0xe3f30d509a1436bbULL, 0xd9a64f068dca7c29ULL, 0xe59b3f57aabba1aeULL, 0x2a3dd4505b478fdcULL},
    {0xada1f8dc7676ed25ULL, 0x2711aa8b5509d516ULL, 0x4ae6acd0c9c92897ULL, 0x56eb3d6b5256d67aULL, 0x1f7a9d55923bf51eULL, 0x3600427d397a7f68ULL, 0xe5076df75b72c3d0ULL, 0xfcd59aa12c6090adULL, 0xcd895e8c68b57a9eULL, 0x41df7ef9d730ae3eULL, 0xee3e2b889abe977dULL, 0xd29bb7edbeb9c405ULL},
    {0x7d5c08eef608e382ULL, 0x89ae889caaf0802cULL, 0xb35a8e976d2af617ULL, 0xdb14234eafaf5173ULL, 0x78f04462d48b1c98ULL, 0x265293b0e47ce88aULL, 0x999a649b69b9d32fULL, 0x64b0a186698e01d3ULL, 0xee0b22d0dfae8bb8ULL, 0x4fd53e50ca04a7eeULL, 0x5762bfe181f25047ULL, 0xf51593e2beb5e3bdULL},
    {0x1e5e2b5760e32477ULL, 0x622462a1f9aaaeedULL, 0xaa284b3ecdb222aeULL, 0x63c8e72f542bf3fcULL, 0x3ba588cacb43b5e0ULL, 0x23eda6f3c99150ddULL, 0xaad3bea4baac9a5aULL, 0xe9da8d699b94184aULL, 0xcdb13f4cd93e024cULL, 0x902cbd0956f655e3ULL, 0x5b4e40ffc759532fULL, 0xde795c20a2357af7ULL}};

const uint64_t EXT_TERM_RC[HALF_EXTERNAL][WIDTH] = {
    {0x7b72c539e0ea4c6eULL, 0x144573dae2ce9976ULL, 0x802028b68f35fc88ULL, 0x6d36c5022c4fe7c2ULL, 0xa205d0ffa9b9def3ULL, 0xf6e7e38b1ea6ba2fULL, 0x34f7909ae5258d64ULL, 0xb0464d9d77b97fcaULL, 0x64ddb9d5de7e00a6ULL, 0x0ed0d75c27975d97ULL, 0x1cbb36f11127338bULL, 0x6673e505cfd0b6baULL},
    {0x605f902830872e01ULL, 0x3fd5eb927e95fe4fULL, 0xe81025b5a24c69cdULL, 0xf7d0ce75de23f74eULL, 0xf39942b6a8585089ULL, 0x6d808a08f7b71df6ULL, 0xf8806b6588f49a8bULL, 0x57df2d8c2a32107aULL, 0x16e7c2074d654a2dULL, 0x213de241fcf33835ULL, 0xb0f2b8905a0976f6ULL, 0xd8e3cf2bbd355417ULL},
    {0xe498691679d9330fULL, 0x763b45d2a3821b28ULL, 0x0908bf65eb0a1f0dULL, 0x7691eb2d194b24f4ULL, 0x0e43551233ae13b2ULL, 0x93c393dbfc2fe76fULL, 0x98f607485d48cdeaULL, 0xe3d95f30309819c0ULL, 0x1ef581a93eaf6acfULL, 0x0b24c1b7a030fca4ULL, 0x624370be5670b327ULL, 0x5f1e28615a11e486ULL},
    {0xfe04051f909e042bULL, 0x7257e5b147fd3803ULL, 0xe6ae134bb82f2e78ULL, 0x5711fd5cf4784511ULL, 0xf83a42660c08c0bcULL, 0x2cd8c96d9a3ce855ULL, 0x7d2ffb1bb0e17271ULL, 0x85ae1528caea3811ULL, 0x52a345d5c7adb0b8ULL, 0x504c4c51f3faee94ULL, 0xbce34a649cfccaf9ULL, 0xe0a3389266fb6dc9ULL}};

uint64_t add(uint64_t a, uint64_t b) {
  unsigned __int128 s = (unsigned __int128)a + b;
  return (uint64_t)(s % P);
}
uint64_t mul(uint64_t a, uint64_t b) { return (uint64_t)(((unsigned __int128)a * b) % P); }
static uint64_t canon(uint64_t a) { return a >= P ? a - P : a; }
static uint64_t exp7(uint64_t x) {
  uint64_t x2 = mul(x, x), x3 = mul(x2, x), x4 = mul(x2, x2);
  return mul(x3, x4);
}

static void mat4(uint64_t* x) {
  uint64_t t01 = add(x[0], x[1]), t23 = add(x[2], x[3]);
  uint64_t t0123 = add(t01, t23);
  uint64_t t01123 = add(t0123, x[1]), t01233 = add(t0123, x[3]);
  uint64_t n3 = add(t01233, add(x[0], x[0]));
  uint64_t n1 = add(t01123, add(x[2], x[2]));
  uint64_t n0 = add(t01123, t01);
  uint64_t n2 = add(t01233, t23);
  x[0] = n0; x[1] = n1; x[2] = n2; x[3] = n3;
}

static void external_linear(uint64_t* s) {
  for (int c = 0; c < WIDTH; c += 4) mat4(s + c);
  uint64_t sums[4];
  for (int k = 0; k < 4; k++) sums[k] = add(add(s[k], s[4 + k]), s[8 + k]);
  for (int i = 0; i < WIDTH; i++) s[i] = add(s[i], sums[i % 4]);
}

static void internal_linear(uint64_t* s) {
  uint64_t sum = 0;
  for (int i = 0; i < WIDTH; i++) sum = add(sum, s[i]);
  for (int i = 0; i < WIDTH; i++) s[i] = add(sum, mul(s[i], canon(DIAG[i])));
}

void permute(uint64_t s[WIDTH]) {
  external_linear(s);
  for (int r = 0; r < HALF_EXTERNAL; r++) {
    for (int i = 0; i < WIDTH; i++) s[i] = exp7(add(s[i], canon(EXT_INIT_RC[r][i])));
    external_linear(s);
  }
  for (int r = 0; r < INTERNAL_ROUNDS; r++) {
    s[0] = exp7(add(s[0], canon(INTERNAL_RC[r])));
    internal_linear(s);
  }
  for (int r = 0; r < HALF_EXTERNAL; r++) {
    for (int i = 0; i < WIDTH; i++) s[i] = exp7(add(s[i], canon(EXT_TERM_RC[r][i])));
    external_linear(s);
  }
}

namespace {
struct Sponge {
  uint64_t st[WIDTH] = {0};
  uint64_t buf[RATE] = {0};
  int n = 0;
  void push(uint64_t f) {
    buf[n++] = f;
    if (n == RATE) {
      for (int i = 0; i < RATE; i++) st[i] = add(st[i], buf[i]);
      permute(st);
      n = 0;
    }
  }
  void absorb_bytes(const uint8_t* in, size_t len) {
    size_t pos = 0;
    for (; pos + 4 <= len; pos += 4) push((uint64_t)(in[pos] | (in[pos + 1] << 8) | (in[pos + 2] << 16) | ((uint32_t)in[pos + 3] << 24)));
    uint8_t last[4] = {0, 0, 0, 0};
    size_t rem = len - pos;
    std::memcpy(last, in + pos, rem);
    last[rem] = 1;  // injective terminator
    push((uint64_t)(last[0] | (last[1] << 8) | (last[2] << 16) | ((uint32_t)last[3] << 24)));
  }
  void finalize() {
    push(1);
    while (n != 0) push(0);
  }
  void digest(uint8_t* out32) const {
    for (int i = 0; i < 4; i++)
      for (int b = 0; b < 8; b++) out32[8 * i + b] = uint8_t(canon(st[i]) >> (8 * b));
  }
};
}  // namespace

std::array<uint8_t, 64> hash_squeeze_twice(const uint8_t* in, size_t len) {
  Sponge s;
  s.absorb_bytes(in, len);
  s.finalize();
  std::array<uint8_t, 64> out;
  s.digest(out.data());
  permute(s.st);
  s.digest(out.data() + 32);
  return out;
}

std::array<uint8_t, 32> hash_bytes(const uint8_t* in, size_t len) {
  Sponge s;
  s.absorb_bytes(in, len);
  s.finalize();
  std::array<uint8_t, 32> out;
  s.digest(out.data());
  return out;
}

}  // namespace poseidon2
}  // namespace opal
