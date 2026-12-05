// Unit tests: crypto primitives against independent implementations
// (Python hashlib / blake3, upstream Rust golden vectors), then each
// registered algorithm's own self-test (CPU reference vs official vectors,
// and GPU-vs-CPU when an OpenCL device is present).
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/bigint.h"
#include "core/json.h"
#include "core/util.h"
#include "crypto/hashes.h"
#include "miner/algorithm.h"
#include "ocl/device.h"

using namespace opal;

static int g_fail = 0, g_pass = 0;
#define CHECK(cond)                                                          \
  do {                                                                       \
    if (cond) g_pass++;                                                      \
    else { g_fail++; std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); } \
  } while (0)
#define CHECK_EQ_HEX(got, want)                                                                              \
  do {                                                                                                       \
    std::string g_ = (got), w_ = (want);                                                                     \
    if (g_ == w_) g_pass++;                                                                                  \
    else { g_fail++; std::printf("FAIL %s:%d\n  got  %s\n  want %s\n", __FILE__, __LINE__, g_.c_str(), w_.c_str()); } \
  } while (0)

static Bytes pattern_data(size_t n) {
  Bytes d(n);
  for (size_t i = 0; i < n; i++) d[i] = uint8_t(i);
  return d;
}

static void test_blake2b_sha3() {
  uint8_t out[64];
  blake2b(out, 32, "abc", 3);
  CHECK_EQ_HEX(to_hex(out, 32), "bddd813c634239723171ef3fee98579b94964e3bb1cb3e427262c8c068d52319");
  Bytes d = pattern_data(5120);
  blake2b(out, 64, d.data(), d.size());
  CHECK_EQ_HEX(to_hex(out, 64),
               "13240ba059ce1f237e8457bffde6ea3c85456f13c39c95b59b4091e4712e5e74b80909092d60b92f543873b6a9ae93db182b06fa1f6e14e12dc173e5359fe91d");
  blake2b(out, 32, d.data(), 128);
  CHECK_EQ_HEX(to_hex(out, 32), "c3582f71ebb2be66fa5dd750f80baae97554f3b015663c8be377cfcb2488c1d1");
  // incremental == one-shot
  Blake2b b(64);
  b.update(d.data(), 100); b.update(d.data() + 100, 5020);
  uint8_t out2[64];
  b.final(out2);
  blake2b(out, 64, d.data(), d.size());
  CHECK(std::memcmp(out, out2, 64) == 0);
  sha3_256(out, d.data(), 136);
  CHECK_EQ_HEX(to_hex(out, 32), "cf3ccff92480a29160c2d38317c430e14749bfee1788106957dfe73f8c4930e5");
  sha3_256(out, "abc", 3);
  CHECK_EQ_HEX(to_hex(out, 32), "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532");
}

static void test_blake3() {
  Bytes d = pattern_data(5120);
  uint8_t key[32];
  for (int i = 0; i < 32; i++) key[i] = uint8_t(i);
  struct V { size_t n; const char* plain; const char* keyed; } vs[] = {
      {0, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262", "73492b19995d71cdb1e9d74decc09809eb732f1b00bc95c27cb15f9dd4d6478f"},
      {1, "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213", "d08b45c6b127ee94f3f8527a0b82a5f80be1695a0eaec6022e772c0eb95a7e8b"},
      {64, "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98", "cfaf838ff320e0d87301dcba02b1a4bb397d65119f57403df2817a51d4025f9b"},
      {1024, "882179b8dbccd285cda241d968cfcccb3156c5edac2fa3761bb6eda7ff8cb172", "c1737bae3953dc7668bf94247b0e40e8d6188d8f8cf9e0b8d042328bc99d6d15"},
      {1025, "3e85e5a7ffcd07c23794c079d43ebb27372d06bb1f75e4b47732fcaaf1a8cf3d", "b3c5ad8f70819da6ec15d3c998b0e0e570b0e1cf2776e4d16d8837da1ad6f1ba"},
      {2048, "1bdccfde0210a8ca178be19c6777cdb4b9a8fd24e7fe2b6b259b98e7aaaa0bb6", "bee2f53d7458f3bcb42159d8be56ec355e7c29cf4fa23662e58c2d79f69b1347"},
      {3073, "8060ed2bccdd1905eeaae7d340a5482e90a0ad3899b52855b7d800d83b648f25", "c9e7dd683d54691fc5a5102166f52e2756388c1fc6090df7c7d52e3a90284687"},
      {5120, "755ae1e177565c02059c4eb273c1e1765f4aebfdd6b958b6bf4f13c922d0e7ce", "b991ff72bd60adbee317a22a79b1dec88a7b34c7266bea5d9c1662b07a45789a"},
  };
  for (auto& v : vs) {
    CHECK_EQ_HEX(to_hex(blake3_hash(d.data(), v.n)), v.plain);
    CHECK_EQ_HEX(to_hex(blake3_hash(d.data(), v.n, key)), v.keyed);
    CHECK_EQ_HEX(to_hex(blake3_hash_parallel(d.data(), v.n, key, 3)), v.keyed);
  }
}

static void test_poseidon2() {
  // Upstream qp-poseidon permutation vectors (P3_ZERO_RESULT / P3_SEQ_RESULT).
  uint64_t st[12] = {0};
  poseidon2::permute(st);
  const uint64_t zero_want[12] = {0xc9bc9432e1686884ULL, 0x03ecbab0dcdd2189ULL, 0x5e7ac885b3dc1215ULL, 0x6ac07513801d191fULL,
                                  0xca5c593fb184dcfcULL, 0x414dec5f3e455287ULL, 0x1a17df170127ae41ULL, 0xe7e592bd0af9b0a5ULL,
                                  0xc71a9b27edc66a4cULL, 0x2728671759ac43c2ULL, 0xb9969c20f7f672f9ULL, 0xc5140b586823b92fULL};
  bool ok = true;
  for (int i = 0; i < 12; i++) ok &= (st[i] % poseidon2::P) == zero_want[i];
  CHECK(ok);
  for (int i = 0; i < 12; i++) st[i] = i + 1;
  poseidon2::permute(st);
  const uint64_t seq_want[12] = {0x7e9574e2a3d6c48bULL, 0x9d7bc16d282d2f2bULL, 0x798826626d94a498ULL, 0x0831011bb22304c7ULL,
                                 0xbdccb5931fffd16cULL, 0xe98687714dacbefcULL, 0xc6a1ed29dd75e027ULL, 0x1aec96681d15f765ULL,
                                 0xc74b2c710b170a23ULL, 0x5fb4aff45e9c24fbULL, 0x1fb3d228db0127ebULL, 0xe201a7e214b16e74ULL};
  ok = true;
  for (int i = 0; i < 12; i++) ok &= (st[i] % poseidon2::P) == seq_want[i];
  CHECK(ok);
  // quantus-miner pow-core NONCE_HASH_KVS golden vectors for get_nonce_hash.
  struct KV { const char* header; const char* nonce; const char* hash; } kvs[] = {
      {"0000000000000000000000000000000000000000000000000000000000000000",
       "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
       "8e64e3d8e0f38f882e8501f9e525df0a95d2e91e9cfc32c9248d756fb07780e2f8fdca2c5a54441e6fcd8d774a5f6aae72f36d1c76bc19f691a0d4f6c607e8cc"},
      {"0101010101010101010101010101010101010101010101010101010101010101",
       "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001",
       "e4ef79db80b642a093d7e38e6a6daac7ec1cca7293ddbe3710b4e6781be4add0b93f7e3440626df5bb23b757436787ba8d3fd0a2652e387f8af5bd8a5cc2ce2f"},
  };
  for (auto& kv : kvs) {
    Bytes in = from_hex(kv.header);
    Bytes n = from_hex(kv.nonce);
    in.insert(in.end(), n.begin(), n.end());
    auto h = poseidon2::hash_squeeze_twice(in.data(), in.size());
    CHECK_EQ_HEX(to_hex(h.data(), 64), kv.hash);
  }
}

static void test_core() {
  Json j = Json::parse(R"({"a":[1,2.5,"x",true,null],"big":115792089237316195423570985008687907853269984665640564039457584007913129639935,"s":"é\n"})");
  CHECK(j["a"].size() == 5);
  CHECK(j["a"][1].as_double() == 2.5);
  CHECK(j["a"][2].as_string() == "x");
  U256 big = U256::parse(j["big"].number_text());
  CHECK(big == U256::max());
  CHECK(Json::parse(j.dump()).dump() == j.dump());
  CHECK(U256::from_dec("12345678901234567890123").to_dec() == "12345678901234567890123");
  U256 one = U256::from_u64(1);
  CHECK(one.shl(200).shr(200) == one);
  U256 t = div_by_double(U256::from_u64(1).shl(224), 2.0);
  CHECK(t == U256::from_u64(1).shl(223));
  CHECK(base64_decode(base64_encode(pattern_data(100))) == pattern_data(100));
  CHECK(base64_encode(Bytes{'h', 'i'}) == "aGk=");
}

int main(int argc, char** argv) {
  bool gpu = true;
  for (int i = 1; i < argc; i++)
    if (std::string(argv[i]) == "--no-gpu") gpu = false;
  test_core();
  test_blake2b_sha3();
  test_blake3();
  test_poseidon2();
  std::printf("primitives: %d passed, %d failed\n", g_pass, g_fail);

  // Per-algorithm self tests (CPU reference vectors + GPU-vs-CPU parity).
  std::vector<ocl::DeviceInfo> devs;
  if (gpu) {
    try {
      devs = ocl::list_devices();
    } catch (const std::exception& e) {
      std::printf("OpenCL unavailable (%s): GPU parity checks skipped\n", e.what());
    }
  }
  for (const AlgorithmInfo* a : AlgorithmRegistry::all()) {
    std::string report;
    bool ok = a->self_test(devs.empty() ? nullptr : &devs[0], report);
    std::printf("[%s] %s\n%s", ok ? "PASS" : "FAIL", a->name.c_str(), report.c_str());
    if (ok) g_pass++;
    else g_fail++;
  }
  std::printf("TOTAL: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
