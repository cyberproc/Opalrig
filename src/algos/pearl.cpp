// Pearl (PRL) - proof of useful work: noisy int7 matrix multiplication.
//
// Port of pearl-research-labs/pearl zk-pow/src/v2 (mine.rs, pearl_noise.rs,
// sanity_checks.rs) and pearl-blake3 (Merkle tree / multi-leaf proofs).
//
//   job_key  = blake3(incomplete_header[76] || mining_config[52])
//   hash_a   = blake3_keyed(job_key, A row-major int8, zero padded to 1 KiB)
//   hash_b   = blake3_keyed(job_key, B^T row-major int8, padded)
//   (cert v3)  hash_x = blake3_keyed(SALT_x, hash_x || dim_le32 || 0^28)
//   b_seed   = blake3(job_key || hash_b),  a_seed = blake3(b_seed || hash_a)
//   A' = A + E_AL * E_AR,  B'^T = B^T + (E_BL * E_BR)^T      (rank-r noise)
//   For every jackpot tile (2 rows x 64 columns, see kernels/pearl.cl) the
//   running dot products are folded into a 16-word transcript whose keyed
//   BLAKE3 hash (key = a_seed) wins when  LE-U256(hash) <= target * 128 * k.
//
// A winning tile is submitted as a PlainProof (bincode, base64) to a local
// pearl-gateway over JSON-RPC 2.0 (getMiningInfo / submitPlainProof). The
// gateway builds the ZK certificate and submits the block, or forwards the
// share to a pool when it runs in pool mode.
#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include "algos/common.h"
#include "core/bigint.h"
#include "core/json.h"
#include "crypto/hashes.h"
#include "net/stratum.h"
#include "algos/pearl_fixture.h"

namespace opal {
namespace {

constexpr uint32_t RANK = 128;          // noise rank (PENALTY_BASE_RANK)
constexpr uint32_t BLOCK_ROWS = 16;     // rows per work-group block
constexpr uint32_t BLOCK_COLS = 256;    // columns per work-group block
constexpr uint32_t TILES_PER_GROUP = 32;
constexpr size_t CHUNK = 1024;          // BLAKE3 chunk / Merkle leaf size

const uint8_t SALT_A[32] = {0x82, 0x49, 0x40, 0x6c, 0xa0, 0xed, 0x15, 0x16, 0x96, 0x16, 0xf6, 0x92, 0xfc, 0xf0, 0x76, 0xf8,
                            0x92, 0xdb, 0xdb, 0x2a, 0x70, 0x23, 0xb8, 0x52, 0xf0, 0xd4, 0x77, 0x19, 0xc3, 0x90, 0x01, 0x7b};
const uint8_t SALT_B[32] = {0x11, 0x30, 0x06, 0x32, 0xec, 0x63, 0x01, 0xca, 0x2b, 0xe2, 0xaf, 0x71, 0x8b, 0x3f, 0x4d, 0x4f,
                            0x1a, 0xe9, 0xc6, 0x39, 0x88, 0xe8, 0xcc, 0x04, 0x48, 0x44, 0x30, 0x1d, 0x71, 0xb8, 0x9a, 0xa9};

// ------------------------------------------------------------- helpers
template <typename F> void parallel_for(size_t n, F fn) {
  unsigned t = std::max(1u, std::min<unsigned>(std::thread::hardware_concurrency(), 16));
  if (n < 64 || t == 1) { fn(0, n); return; }
  std::vector<std::thread> th;
  size_t per = (n + t - 1) / t;
  for (unsigned i = 0; i < t; i++) {
    size_t b = i * per, e = std::min(n, b + per);
    if (b >= e) break;
    th.emplace_back([=, &fn] { fn(b, e); });
  }
  for (auto& x : th) x.join();
}

Digest32 b3(const void* p, size_t n, const uint8_t* key = nullptr) { return blake3_hash(p, n, key); }

Digest32 b3_concat(const Digest32& a, const Digest32& b) {
  uint8_t buf[64];
  std::memcpy(buf, a.data(), 32);
  std::memcpy(buf + 32, b.data(), 32);
  return b3(buf, 64);
}

// ------------------------------------------------------- periodic pattern
struct Pattern {
  uint32_t shape[3][2];  // (stride, length)

  static Pattern from_list(const std::vector<uint32_t>& pattern) {
    if (pattern.empty() || pattern[0] != 0) throw std::invalid_argument("pattern must start at 0");
    std::vector<uint32_t> p = pattern;
    std::vector<std::pair<uint32_t, uint32_t>> sv;
    while (p.size() > 1) {
      bool found = false;
      for (size_t period = 1; period < p.size(); period++) {
        if (p.size() % period) continue;
        uint32_t s = p[period];
        bool ok = true;
        for (size_t i = 0; i + period < p.size() && ok; i++) ok = p[i] + s == p[i + period];
        if (ok) {
          sv.push_back({s, (uint32_t)(p.size() / period)});
          p.resize(period);
          found = true;
          break;
        }
      }
      if (!found) throw std::invalid_argument("pattern is not periodic");
    }
    std::reverse(sv.begin(), sv.end());
    uint32_t period = sv.empty() ? 1 : sv.back().first * sv.back().second;
    while (sv.size() < 3) sv.push_back({period, 1});
    if (sv.size() > 3) throw std::invalid_argument("pattern needs more than 3 dimensions");
    Pattern r;
    for (int i = 0; i < 3; i++) { r.shape[i][0] = sv[i].first; r.shape[i][1] = sv[i].second; }
    return r;
  }
  std::array<uint8_t, 6> to_bytes() const {
    std::array<uint8_t, 6> d{};
    uint32_t min_stride = 1;
    for (int i = 0; i < 3; i++) {
      d[2 * i] = (uint8_t)(shape[i][0] / min_stride - 1);
      d[2 * i + 1] = (uint8_t)(shape[i][1] - 1);
      min_stride = shape[i][0] * shape[i][1];
    }
    return d;
  }
  std::vector<uint32_t> to_list() const {
    std::vector<uint32_t> res{0};
    for (int d = 0; d < 3; d++) {
      std::vector<uint32_t> nr;
      for (uint32_t i = 0; i < shape[d][1]; i++)
        for (uint32_t r : res) nr.push_back(r + i * shape[d][0]);
      res = nr;
    }
    std::sort(res.begin(), res.end());
    return res;
  }
  bool offset_is_valid(uint32_t off) const {
    for (int d = 2; d >= 0; d--) {
      off %= shape[d][0] * shape[d][1];
      if (off >= shape[d][0]) return false;
    }
    return true;
  }
  uint32_t period() const { return shape[2][0] * shape[2][1]; }
};

const std::vector<uint32_t>& rows_list() {
  static const std::vector<uint32_t> v{0, 8};
  return v;
}
const std::vector<uint32_t>& cols_list() {
  static const std::vector<uint32_t> v = [] {
    std::vector<uint32_t> c;
    for (uint32_t i = 0; i < 32; i++) { c.push_back(8 * i); c.push_back(8 * i + 1); }
    return c;
  }();
  return v;
}

// MiningConfiguration::to_bytes (52 bytes, dense / no MoE trailer).
std::array<uint8_t, 52> mining_config_bytes(uint32_t k, uint32_t rank, const Pattern& rows, const Pattern& cols) {
  std::array<uint8_t, 52> b{};
  store_le32(b.data(), k);
  b[4] = (uint8_t)rank; b[5] = (uint8_t)(rank >> 8);
  b[6] = b[7] = 0;  // MMAType::Int7xInt7ToInt32
  auto rp = rows.to_bytes();
  auto cp = cols.to_bytes();
  std::memcpy(b.data() + 8, rp.data(), 6);
  std::memcpy(b.data() + 14, cp.data(), 6);
  return b;
}

// Bitcoin compact -> 256-bit target (proof_utils::nbits_to_difficulty).
U256 nbits_to_target(uint32_t nbits) {
  uint32_t exp = nbits >> 24, mant = nbits & 0xFFFFFF;
  if (!mant || !exp || (mant & 0x800000)) return U256();
  U256 t;
  t.w[0] = mant;
  if (exp <= 3) return U256::from_dec(std::to_string(mant >> (8 * (3 - exp))));
  if (8 * (exp - 3) >= 256) return U256::max();
  return t.shl(8 * (exp - 3));
}

// sanity_checks::extract_difficulty_bound / penalized bound (equal for r=128).
U256 jackpot_bound(const U256& target, uint32_t k) {
  uint64_t factor = (uint64_t)rows_list().size() * cols_list().size() * (k - k % RANK);
  bool of = false;
  U256 b = target.mul_u64(factor, &of);
  return of ? U256::max() : b;
}

// --------------------------------------------------------- Merkle tree
using CV = std::array<uint32_t, 8>;

struct MerkleTree {
  uint32_t kw[8];
  std::vector<std::vector<CV>> layers;  // layers[0] = leaf chaining values
  Digest32 root{};
  size_t leaves = 0;

  // data.size() must be a multiple of CHUNK and > CHUNK.
  void build(const uint8_t* data, size_t len, const Digest32& key) {
    blake3::key_words(key.data(), kw);
    leaves = len / CHUNK;
    layers.assign(1, std::vector<CV>(leaves));
    auto& l0 = layers[0];
    parallel_for(leaves, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; i++) blake3::chunk_cv(kw, blake3::KEYED_HASH, data + i * CHUNK, CHUNK, i, l0[i].data());
    });
    while (layers.back().size() > 2) {
      const auto& prev = layers.back();
      std::vector<CV> next((prev.size() + 1) / 2);
      for (size_t i = 0; i + 1 < prev.size(); i += 2)
        blake3::parent_cv(kw, blake3::KEYED_HASH, prev[i].data(), prev[i + 1].data(), false, next[i / 2].data());
      if (prev.size() % 2) next.back() = prev.back();  // odd node carried up
      layers.push_back(std::move(next));
    }
    CV r;
    const auto& top = layers.back();
    blake3::parent_cv(kw, blake3::KEYED_HASH, top[0].data(), top[1].data(), true, r.data());
    blake3::words_to_bytes(r.data(), root.data());
  }
};

struct MultiProof {
  std::vector<uint64_t> leaf_indices;
  std::vector<Digest32> siblings;
};

// pearl_blake3::MerkleTree::get_multileaf_proof
MultiProof multileaf_proof(const MerkleTree& t, const std::set<uint64_t>& leaves) {
  MultiProof p;
  p.leaf_indices.assign(leaves.begin(), leaves.end());
  std::set<uint64_t> cur = leaves;
  uint64_t level_len = t.leaves;
  size_t level = 0;
  while (level_len > 1 && !cur.empty()) {
    const auto& nodes = t.layers[level];
    for (uint64_t i : cur) {
      uint64_t sib;
      if (i % 2 == 1) {
        if (cur.count(i - 1)) continue;
        sib = i - 1;
      } else {
        if (cur.count(i + 1) || i + 1 >= level_len) continue;
        sib = i + 1;
      }
      Digest32 d;
      blake3::words_to_bytes(nodes[sib].data(), d.data());
      p.siblings.push_back(d);
    }
    std::set<uint64_t> next;
    for (uint64_t i : cur) next.insert(i / 2);
    cur.swap(next);
    level_len = (level_len + 1) / 2;
    level++;
  }
  return p;
}

// Independent re-computation of the root from leaves + siblings (used by the
// self test to validate proof ordering).
bool verify_multiproof(const uint32_t kw[8], const std::map<uint64_t, const uint8_t*>& leaf_data, uint64_t total,
                       const std::vector<Digest32>& siblings, const Digest32& root) {
  std::map<uint64_t, CV> cur;
  for (auto& [i, d] : leaf_data) blake3::chunk_cv(kw, blake3::KEYED_HASH, d, CHUNK, i, cur[i].data());
  size_t si = 0;
  uint64_t len = total;
  auto sib = [&](CV& out) {
    if (si >= siblings.size()) return false;
    for (int w = 0; w < 8; w++) out[w] = load_le32(siblings[si].data() + 4 * w);
    si++;
    return true;
  };
  while (len > 2) {
    std::map<uint64_t, CV> next;
    for (auto& [i, cv] : cur) {
      uint64_t parent = i / 2;
      if (next.count(parent)) continue;
      CV l, r;
      if (i % 2 == 1) {
        r = cv;
        if (!sib(l)) return false;
      } else if (i + 1 >= len) {
        next[parent] = cv;  // carried
        continue;
      } else {
        l = cv;
        auto it = cur.find(i + 1);
        if (it != cur.end()) r = it->second;
        else if (!sib(r)) return false;
      }
      blake3::parent_cv(kw, blake3::KEYED_HASH, l.data(), r.data(), false, next[parent].data());
    }
    cur.swap(next);
    len = (len + 1) / 2;
  }
  CV l, r;
  if (cur.count(0)) l = cur[0]; else if (!sib(l)) return false;
  if (cur.count(1)) r = cur[1]; else if (!sib(r)) return false;
  if (si != siblings.size()) return false;
  CV out;
  blake3::parent_cv(kw, blake3::KEYED_HASH, l.data(), r.data(), true, out.data());
  Digest32 got;
  blake3::words_to_bytes(out.data(), got.data());
  return got == root;
}

// ---------------------------------------------------------------- noise
const uint8_t* label(char which) {
  static uint8_t a[32] = {'A', '_', 't', 'e', 'n', 's', 'o', 'r'}, b[32] = {'B', '_', 't', 'e', 'n', 's', 'o', 'r'};
  return which == 'A' ? a : b;
}

Digest32 random_hash(uint32_t index, const uint8_t* seed_label, const Digest32& key, int prepend) {
  uint8_t msg[64] = {};
  store_le32(msg + 4 * prepend, index + 1);
  std::memcpy(msg + 32, seed_label, 32);
  return b3(msg, 64, key.data());
}

// Rows [0, rows) of a uniform r-column matrix, values in [-32, 31].
std::vector<int8_t> uniform_matrix(const uint8_t* lbl, const Digest32& key, uint32_t rows, uint32_t r) {
  std::vector<int8_t> out((size_t)rows * r);
  size_t blocks = out.size() / 32;
  parallel_for(blocks, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; i++) {
      Digest32 h = random_hash((uint32_t)i, lbl, key, 0);
      for (int j = 0; j < 32; j++) out[i * 32 + j] = (int8_t)((h[j] & 63) - 32);
    }
  });
  return out;
}

std::vector<std::array<uint32_t, 2>> permutation_matrix(const uint8_t* lbl, const Digest32& key, uint32_t k, uint32_t r) {
  std::vector<std::array<uint32_t, 2>> res(k);
  for (uint32_t i = 0; i * 8 < k; i++) {
    Digest32 h = random_hash(i, lbl, key, 1);
    for (uint32_t j = 0; j < 8 && i * 8 + j < k; j++) {
      uint32_t u = load_le32(h.data() + 4 * j);
      uint32_t first = u & (r - 1);
      uint32_t second = first ^ (1 + (uint32_t)(((uint64_t)(r - 1) * u) >> 32));
      res[i * 8 + j] = {first, second};
    }
  }
  return res;
}

// ----------------------------------------------------------- the job
struct PearlWork : Work {
  Arr<76> header{};
  U256 target;
  std::string target_text;  // decimal, echoed back verbatim
  int cert_version = 3;
};

struct Dims {
  uint32_t m, n, k;
};

// commitment -> (b_seed, a_seed); cert v3 binds each root to its dimension.
void derive_noise_seeds(const Digest32& job_key, const Digest32& root_a, const Digest32& root_b, uint32_t m, uint32_t n,
                        bool salted, Digest32& b_seed, Digest32& a_seed) {
  Digest32 ha = root_a, hb = root_b;
  if (salted) {
    uint8_t msg[64] = {};
    std::memcpy(msg, root_a.data(), 32);
    store_le32(msg + 32, m);
    ha = b3(msg, 64, SALT_A);
    std::memset(msg, 0, 64);
    std::memcpy(msg, root_b.data(), 32);
    store_le32(msg + 32, n);
    hb = b3(msg, 64, SALT_B);
  }
  b_seed = b3_concat(job_key, hb);
  a_seed = b3_concat(b_seed, ha);
}

// Jackpot transcript hash of one tile from its noised rows / columns.
Digest32 jackpot_hash(const std::vector<std::vector<int8_t>>& ra, const std::vector<std::vector<int8_t>>& cb, uint32_t k,
                      uint32_t rank, const Digest32& a_seed) {
  std::vector<int32_t> acc(ra.size() * cb.size(), 0);
  uint32_t jackpot[16] = {};
  for (uint32_t ll = rank; ll <= k; ll += rank) {
    uint32_t x = 0;
    for (size_t u = 0; u < ra.size(); u++)
      for (size_t v = 0; v < cb.size(); v++) {
        int32_t& s = acc[u * cb.size() + v];
        for (uint32_t l = ll - rank; l < ll; l++) s += (int32_t)ra[u][l] * (int32_t)cb[v][l];
        x ^= (uint32_t)s;
      }
    uint32_t tid = (ll / rank - 1) % 16;
    jackpot[tid] = ((jackpot[tid] << 13) | (jackpot[tid] >> 19)) ^ x;
  }
  uint8_t msg[64];
  for (int i = 0; i < 16; i++) store_le32(msg + 4 * i, jackpot[i]);
  return b3(msg, 64, a_seed.data());
}

// Everything derived from (header, matrices): seeds, noise, Merkle trees.
struct Commitment {
  Digest32 job_key{}, a_seed{}, b_seed{};
  MerkleTree ta, tb;
  std::vector<int8_t> eal, ebr;  // m x r, n x r
  std::vector<std::array<uint32_t, 2>> par, pbl;  // k pairs each
  U256 bound, net_bound;

  void compute(const PearlWork& w, const Dims& d, const std::vector<int8_t>& A, const std::vector<int8_t>& BT) {
    auto cfg = mining_config_bytes(d.k, RANK, Pattern::from_list(rows_list()), Pattern::from_list(cols_list()));
    uint8_t jk[128];
    std::memcpy(jk, w.header.data(), 76);
    std::memcpy(jk + 76, cfg.data(), 52);
    job_key = b3(jk, 128);
    ta.build((const uint8_t*)A.data(), A.size(), job_key);
    tb.build((const uint8_t*)BT.data(), BT.size(), job_key);
    derive_noise_seeds(job_key, ta.root, tb.root, d.m, d.n, w.cert_version >= 3, b_seed, a_seed);
    eal = uniform_matrix(label('A'), a_seed, d.m, RANK);
    par = permutation_matrix(label('A'), a_seed, d.k, RANK);
    pbl = permutation_matrix(label('B'), b_seed, d.k, RANK);
    ebr = uniform_matrix(label('B'), b_seed, d.n, RANK);
    bound = jackpot_bound(w.target, d.k);
    net_bound = jackpot_bound(nbits_to_target(load_le32(w.header.data() + 72)), d.k);
  }

  // Noised row of A (or of B^T): signal + E_L[row][first] - E_L[row][second].
  void noised_row(bool is_a, const int8_t* signal, uint32_t row, uint32_t k, int8_t* out) const {
    const int8_t* e = (is_a ? eal.data() : ebr.data()) + (size_t)row * RANK;
    const auto& p = is_a ? par : pbl;
    for (uint32_t l = 0; l < k; l++) out[l] = (int8_t)(signal[l] + e[p[l][0]] - e[p[l][1]]);
  }
};

// CPU reference of the jackpot hash of one tile.
Digest32 tile_hash(const Commitment& c, const Dims& d, const std::vector<int8_t>& A, const std::vector<int8_t>& BT,
                   const std::vector<uint32_t>& rows, const std::vector<uint32_t>& cols) {
  std::vector<std::vector<int8_t>> ra(rows.size(), std::vector<int8_t>(d.k)), cb(cols.size(), std::vector<int8_t>(d.k));
  for (size_t i = 0; i < rows.size(); i++) c.noised_row(true, &A[(size_t)rows[i] * d.k], rows[i], d.k, ra[i].data());
  for (size_t i = 0; i < cols.size(); i++) c.noised_row(false, &BT[(size_t)cols[i] * d.k], cols[i], d.k, cb[i].data());
  return jackpot_hash(ra, cb, d.k, RANK, c.a_seed);
}

// ------------------------------------------------------- PlainProof
struct Bincode {
  Bytes b;
  void u64(uint64_t v) { uint8_t t[8]; store_le64(t, v); b.insert(b.end(), t, t + 8); }
  void raw(const uint8_t* p, size_t n) { b.insert(b.end(), p, p + n); }
};

void encode_matrix_proof(Bincode& out, const MerkleTree& t, const std::vector<int8_t>& M, uint32_t cols,
                         const std::vector<uint32_t>& rows) {
  std::set<uint64_t> leaves;
  for (uint32_t r : rows) {
    uint64_t first = (uint64_t)r * cols / CHUNK, last = ((uint64_t)(r + 1) * cols - 1) / CHUNK;
    for (uint64_t i = first; i <= last; i++) leaves.insert(i);
  }
  MultiProof p = multileaf_proof(t, leaves);
  out.u64(p.leaf_indices.size());  // leaf_data: Vec<Vec<u8>>
  for (uint64_t i : p.leaf_indices) {
    out.u64(CHUNK);
    out.raw((const uint8_t*)M.data() + i * CHUNK, CHUNK);
  }
  out.u64(p.leaf_indices.size());
  for (uint64_t i : p.leaf_indices) out.u64(i);
  out.u64(t.leaves);
  out.raw(t.root.data(), 32);
  out.u64(p.siblings.size());
  for (auto& s : p.siblings) out.raw(s.data(), 32);
  out.u64(rows.size());  // MatrixMerkleProof.row_indices
  for (uint32_t r : rows) out.u64(r);
}

Bytes build_plain_proof(const Commitment& c, const Dims& d, const std::vector<int8_t>& A, const std::vector<int8_t>& BT,
                        const std::vector<uint32_t>& rows, const std::vector<uint32_t>& cols) {
  Bincode o;
  o.u64(d.m); o.u64(d.n); o.u64(d.k); o.u64(RANK);
  encode_matrix_proof(o, c.ta, A, d.k, rows);
  encode_matrix_proof(o, c.tb, BT, d.k, cols);
  o.b.push_back(0x00);  // moe: None
  return o.b;
}

// ------------------------------------------------- PlainProof verifier
// Independent re-implementation of zk-pow v2 parse_plain_proof +
// verify_plain_proof (dense only). Every proof is checked with it before
// it leaves the miner, and it is validated against the reference fixture.
struct MatrixProofView {
  std::map<uint64_t, const uint8_t*> leaves;
  uint64_t total_leaves = 0;
  Digest32 root{};
  std::vector<Digest32> siblings;
  std::vector<uint32_t> rows;
};
struct ProofView {
  uint64_t m = 0, n = 0, k = 0, rank = 0;
  MatrixProofView a, bt;
};

struct Reader {
  const uint8_t* p;
  size_t n, i = 0;
  const uint8_t* take(size_t len) {
    if (n - i < len) throw std::runtime_error("truncated PlainProof");
    const uint8_t* r = p + i;
    i += len;
    return r;
  }
  uint64_t u64() { return load_le64(take(8)); }
  uint64_t count(size_t elem) {
    uint64_t c = u64();
    if (c > (n - i) / std::max<size_t>(elem, 1)) throw std::runtime_error("bad length in PlainProof");
    return c;
  }
};

void parse_matrix_proof(Reader& r, MatrixProofView& v) {
  uint64_t nl = r.count(8 + CHUNK);
  std::vector<const uint8_t*> data;
  for (uint64_t i = 0; i < nl; i++) {
    if (r.u64() != CHUNK) throw std::runtime_error("leaf is not 1024 bytes");
    data.push_back(r.take(CHUNK));
  }
  if (r.count(8) != nl) throw std::runtime_error("leaf_indices / leaf_data length mismatch");
  for (uint64_t i = 0; i < nl; i++) v.leaves[r.u64()] = data[i];
  if (v.leaves.size() != nl) throw std::runtime_error("duplicate leaf index");
  v.total_leaves = r.u64();
  std::memcpy(v.root.data(), r.take(32), 32);
  uint64_t ns = r.count(32);
  for (uint64_t i = 0; i < ns; i++) {
    Digest32 d;
    std::memcpy(d.data(), r.take(32), 32);
    v.siblings.push_back(d);
  }
  uint64_t nr = r.count(8);
  for (uint64_t i = 0; i < nr; i++) {
    uint64_t x = r.u64();
    if (x >> 32) throw std::runtime_error("row index out of range");
    v.rows.push_back((uint32_t)x);
  }
}

ProofView parse_plain_proof(const Bytes& b) {
  Reader r{b.data(), b.size()};
  ProofView v;
  v.m = r.u64(); v.n = r.u64(); v.k = r.u64(); v.rank = r.u64();
  parse_matrix_proof(r, v.a);
  parse_matrix_proof(r, v.bt);
  if (r.i + 1 != b.size() || b.back() != 0) throw std::runtime_error("expected dense proof (moe = None) at the end");
  return v;
}

std::pair<Pattern, uint32_t> list_to_pattern(const std::vector<uint32_t>& idx) {
  if (idx.empty()) throw std::runtime_error("empty index list");
  for (size_t i = 1; i < idx.size(); i++)
    if (idx[i] <= idx[i - 1]) throw std::runtime_error("indices not strictly increasing");
  std::vector<uint32_t> norm;
  for (uint32_t x : idx) norm.push_back(x - idx[0]);
  Pattern p = Pattern::from_list(norm);
  if (!p.offset_is_valid(idx[0])) throw std::runtime_error("tile offset not valid for its pattern");
  return {p, idx[0]};
}

// Bytes [off, off+len) of the committed matrix, from the proof's leaves.
std::vector<int8_t> extract_strip(const MatrixProofView& v, uint64_t off, uint64_t len) {
  std::vector<int8_t> out(len);
  for (uint64_t i = 0; i < len;) {
    uint64_t leaf = (off + i) / CHUNK, o = (off + i) % CHUNK;
    auto it = v.leaves.find(leaf);
    if (it == v.leaves.end()) throw std::runtime_error("proof lacks a leaf covering a tile row");
    uint64_t n = std::min<uint64_t>(CHUNK - o, len - i);
    std::memcpy(&out[i], it->second + o, n);
    i += n;
  }
  return out;
}

struct VerifyResult {
  Digest32 hash{};
  U256 bound;           // target * h * w * dpl  (consensus bound)
  bool rank_ok = false;  // rank >= 128 and hash within the rank-penalised bound
};

// Throws on any structural / commitment error. The caller compares
// result.hash with result.bound.
VerifyResult verify_plain_proof(const Arr<76>& header, const ProofView& p, bool salted, const U256& target) {
  if (p.m >> 24 || p.n >> 24 || p.k > 65536 || p.k % 64 || p.rank < 32 || p.rank > 1024 || (p.rank & (p.rank - 1)))
    throw std::runtime_error("dimensions out of range");
  if (p.k < 16 * p.rank || p.k < 1024) throw std::runtime_error("k too small for rank");
  uint32_t m = (uint32_t)p.m, n = (uint32_t)p.n, k = (uint32_t)p.k, rank = (uint32_t)p.rank;
  auto [rp, t_rows] = list_to_pattern(p.a.rows);
  auto [cp, t_cols] = list_to_pattern(p.bt.rows);
  if (p.a.rows.back() >= m || p.bt.rows.back() >= n) throw std::runtime_error("tile outside the matrix");
  auto cfg = mining_config_bytes(k, rank, rp, cp);
  uint8_t jk[128];
  std::memcpy(jk, header.data(), 76);
  std::memcpy(jk + 76, cfg.data(), 52);
  Digest32 job_key = b3(jk, 128);
  uint32_t kw[8];
  blake3::key_words(job_key.data(), kw);
  auto leaves_for = [](uint64_t rows, uint64_t k) { return (rows * k + CHUNK - 1) / CHUNK; };
  if (p.a.total_leaves != leaves_for(m, k) || p.bt.total_leaves != leaves_for(n, k))
    throw std::runtime_error("Merkle tree size does not match m/n/k");
  if (!verify_multiproof(kw, p.a.leaves, p.a.total_leaves, p.a.siblings, p.a.root))
    throw std::runtime_error("A Merkle proof does not reproduce its root");
  if (!verify_multiproof(kw, p.bt.leaves, p.bt.total_leaves, p.bt.siblings, p.bt.root))
    throw std::runtime_error("B^T Merkle proof does not reproduce its root");
  Digest32 b_seed, a_seed;
  derive_noise_seeds(job_key, p.a.root, p.bt.root, m, n, salted, b_seed, a_seed);

  uint32_t dpl = k - k % rank;
  auto par = permutation_matrix(label('A'), a_seed, k, rank);
  auto pbl = permutation_matrix(label('B'), b_seed, k, rank);
  auto noised = [&](const MatrixProofView& v, const uint8_t* lbl, const Digest32& key,
                    const std::vector<std::array<uint32_t, 2>>& perm) {
    std::vector<std::vector<int8_t>> out;
    for (uint32_t row : v.rows) {
      auto s = extract_strip(v, (uint64_t)row * k, dpl);
      for (int8_t x : s)
        if (x < -64 || x > 64) throw std::runtime_error("matrix value outside [-64, 64]");
      // E_L row: hash blocks row*r/32 .. (row+1)*r/32
      std::vector<int8_t> e(rank);
      for (uint32_t b = 0; b < rank / 32; b++) {
        Digest32 h = random_hash(row * (rank / 32) + b, lbl, key, 0);
        for (int j = 0; j < 32; j++) e[b * 32 + j] = (int8_t)((h[j] & 63) - 32);
      }
      for (uint32_t l = 0; l < dpl; l++) s[l] = (int8_t)(s[l] + e[perm[l][0]] - e[perm[l][1]]);
      out.push_back(std::move(s));
    }
    return out;
  };
  auto ra = noised(p.a, label('A'), a_seed, par);
  auto cb = noised(p.bt, label('B'), b_seed, pbl);
  VerifyResult res;
  res.hash = jackpot_hash(ra, cb, dpl, rank, a_seed);
  uint64_t tile = (uint64_t)ra.size() * cb.size();
  bool of = false;
  res.bound = target.mul_u64(tile * dpl, &of);
  if (of) res.bound = U256::max();
  U256 h = U256::from_le_bytes(res.hash.data(), 32);
  U256 pen = target.mul_u64(tile * (dpl / rank) * 128, &of);
  res.rank_ok = rank >= 128 && !of && h <= pen;
  return res;
}

std::vector<uint32_t> tile_rows(uint32_t row_block, uint32_t r0) {
  uint32_t base = row_block * BLOCK_ROWS + r0;
  std::vector<uint32_t> v;
  for (uint32_t x : rows_list()) v.push_back(base + x);
  return v;
}
std::vector<uint32_t> tile_cols(uint32_t col_block, uint32_t ct) {
  uint32_t base = col_block * BLOCK_COLS + 2 * ct;
  std::vector<uint32_t> v;
  for (uint32_t x : cols_list()) v.push_back(base + x);
  return v;
}

double target_difficulty(const U256& target) {
  // relative to the bitcoin difficulty-1 target 0xFFFF << 208
  return 65535.0 * std::ldexp(1.0, 208) / std::max(target.to_double(), 1.0);
}

Dims dims_from(const AlgoOptions& o, bool gpu) {
  Dims d;
  d.m = (uint32_t)o.get_int("pearl.m", gpu ? 8192 : 256);
  d.n = (uint32_t)o.get_int("pearl.n", gpu ? 8192 : 512);
  d.k = (uint32_t)o.get_int("pearl.k", gpu ? 4096 : 2048);
  if (d.m % BLOCK_ROWS || d.m < 32) throw std::invalid_argument("pearl.m must be a multiple of 16 (>= 32)");
  if (d.n % BLOCK_COLS) throw std::invalid_argument("pearl.n must be a multiple of 256");
  if (d.k % RANK || d.k < 16 * RANK || d.k > 65536)
    throw std::invalid_argument("pearl.k must be a multiple of 128 in [2048, 65536]");
  return d;
}

// ------------------------------------------------------------- worker
class PearlWorker : public DeviceWorker {
 public:
  PearlWorker(ocl::Context& ctx, const AlgoOptions& o, Dims d) : ctx_(ctx), d_(d) {
    prog_ = ctx.build("pearl.cl", "-DRANK=" + std::to_string(RANK));
    k_ = prog_.kernel("pearl_search");
    size_t a_bytes = (size_t)d_.m * d_.k, b_bytes = (size_t)d_.n * d_.k;
    if (a_bytes > ctx.device().max_alloc || b_bytes > ctx.device().max_alloc)
      throw std::runtime_error("pearl matrices exceed the device's max allocation; lower pearl.m/n/k");
    ga_ = ctx.alloc(a_bytes, CL_MEM_READ_ONLY);
    gb_ = ctx.alloc(b_bytes, CL_MEM_READ_ONLY);
    key_ = ctx.alloc(32, CL_MEM_READ_ONLY);
    bnd_ = ctx.alloc(32, CL_MEM_READ_ONLY);
    res_ = ctx.alloc((1 + 2 * MAX_RESULTS) * 4);
    dbg_ = ctx.alloc(64);
    col_blocks_ = d_.n / BLOCK_COLS;
    row_blocks_ = d_.m / BLOCK_ROWS;
    size_t groups = batch_size(ctx, o, 19, 9) / 256;
    rows_per_batch_ = (uint32_t)std::max<size_t>(1, std::min<size_t>(row_blocks_, groups / col_blocks_));
    A_.resize(a_bytes);
    BT_.resize(b_bytes);
  }

  void set_work(const std::shared_ptr<const Work>& w) override {
    work_ = std::static_pointer_cast<const PearlWork>(w);
    if (!have_matrices_) new_matrices();
    prepare();
  }

  uint64_t run_batch(std::vector<Share>& out) override {
    if (cursor_ >= row_blocks_) {
      new_matrices();
      prepare();
    }
    uint32_t rb = std::min(rows_per_batch_, row_blocks_ - cursor_);
    ctx_.fill_zero(res_, 4);
    k_.arg(0, ga_).arg(1, gb_).arg(2, d_.n).arg(3, d_.k).arg(4, col_blocks_).arg(5, cursor_).arg(6, key_).arg(7, bnd_)
        .arg(8, res_).arg(9, (cl_uint)0).arg(10, dbg_);
    ctx_.run(k_, (size_t)rb * col_blocks_ * 256, 256);
    uint32_t res[1 + 2 * MAX_RESULTS];
    ctx_.read(res_, res, sizeof res);
    uint32_t n = std::min(res[0], MAX_RESULTS);
    for (uint32_t i = 0; i < n; i++) {
      uint32_t g = res[1 + 2 * i], t = res[2 + 2 * i];
      auto rows = tile_rows(g / col_blocks_, t / 4);
      auto cols = tile_cols(g % col_blocks_, t % 4);
      Digest32 h = tile_hash(c_, d_, A_, BT_, rows, cols);
      U256 hv = U256::from_le_bytes(h.data(), 32);
      if (!(hv <= c_.bound)) {
        LOGW("pearl", "GPU reported a tile that fails CPU verification (row ", rows[0], ", col ", cols[0], ")");
        continue;
      }
      Share s;
      s.work = work_;
      uint8_t pos[8];
      store_le32(pos, rows[0]);
      store_le32(pos + 4, cols[0]);
      s.nonce.assign(pos, pos + 8);
      s.hash.assign(h.begin(), h.end());
      s.extra = build_plain_proof(c_, d_, A_, BT_, rows, cols);
      try {  // independent end-to-end check of the proof we are about to send
        VerifyResult v = verify_plain_proof(work_->header, parse_plain_proof(s.extra), work_->cert_version >= 3,
                                            work_->target);
        if (v.hash != h || !v.rank_ok) throw std::runtime_error("jackpot mismatch");
      } catch (const std::exception& e) {
        LOGE("pearl", "internal error: built proof fails verification: ", e.what());
        continue;
      }
      s.difficulty = work_->share_difficulty * c_.bound.to_double() / std::max(hv.to_double(), 1.0);
      s.block_candidate = hv <= c_.net_bound;
      out.push_back(std::move(s));
    }
    cursor_ += rb;
    return (uint64_t)rb * col_blocks_ * TILES_PER_GROUP;
  }

  std::string status() const override {
    return "m=" + std::to_string(d_.m) + " n=" + std::to_string(d_.n) + " k=" + std::to_string(d_.k);
  }

  // --- test hooks
  void debug_hashes(std::vector<uint32_t>& out) {
    uint32_t groups = row_blocks_ * col_blocks_;
    auto dbg = ctx_.alloc((size_t)groups * TILES_PER_GROUP * 32);
    ctx_.fill_zero(res_, 4);
    k_.arg(0, ga_).arg(1, gb_).arg(2, d_.n).arg(3, d_.k).arg(4, col_blocks_).arg(5, (cl_uint)0).arg(6, key_).arg(7, bnd_)
        .arg(8, res_).arg(9, (cl_uint)1).arg(10, dbg);
    ctx_.run(k_, (size_t)groups * 256, 256);
    out.resize((size_t)groups * TILES_PER_GROUP * 8);
    ctx_.read(dbg, out.data(), out.size() * 4);
  }
  const Commitment& commitment() const { return c_; }
  const std::vector<int8_t>& A() const { return A_; }
  const std::vector<int8_t>& BT() const { return BT_; }
  const Dims& dims() const { return d_; }
  uint32_t col_blocks() const { return col_blocks_; }

 private:
  ocl::Context& ctx_;
  Dims d_;
  ocl::Program prog_;
  ocl::Kernel k_;
  ocl::Buffer ga_, gb_, key_, bnd_, res_, dbg_;
  uint32_t col_blocks_, row_blocks_, rows_per_batch_, cursor_ = 0;
  std::shared_ptr<const PearlWork> work_;
  std::vector<int8_t> A_, BT_;
  bool have_matrices_ = false;
  Commitment c_;

  void new_matrices() {
    auto fill = [](std::vector<int8_t>& v) {
      parallel_for(v.size() / 8, [&](size_t b, size_t e) {
        uint64_t s = random_u64();
        for (size_t i = b; i < e; i++) {
          s += 0x9E3779B97F4A7C15ULL;  // splitmix64
          uint64_t z = s;
          z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
          z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
          z ^= z >> 31;
          for (int j = 0; j < 8; j++) v[i * 8 + j] = (int8_t)((((z >> (8 * j)) & 0xFF) * 129 >> 8) - 64);
        }
      });
    };
    fill(A_);
    fill(BT_);
    have_matrices_ = true;
  }

  // Commitment + noise for the current (work, matrices); uploads noised data.
  void prepare() {
    double t0 = now_seconds();
    c_.compute(*work_, d_, A_, BT_);
    std::vector<int8_t> buf((size_t)d_.m * d_.k);
    parallel_for(d_.m, [&](size_t b, size_t e) {
      for (size_t r = b; r < e; r++) c_.noised_row(true, &A_[r * d_.k], (uint32_t)r, d_.k, &buf[r * d_.k]);
    });
    ctx_.write(ga_, buf.data(), buf.size());
    // B^T interleaved: word q of column c at [q * n + c]
    std::vector<int8_t> row((size_t)d_.k);
    buf.assign((size_t)d_.n * d_.k, 0);
    uint32_t kw = d_.k / 4;
    parallel_for(d_.n, [&](size_t b, size_t e) {
      std::vector<int8_t> nr(d_.k);
      for (size_t c = b; c < e; c++) {
        c_.noised_row(false, &BT_[c * d_.k], (uint32_t)c, d_.k, nr.data());
        for (uint32_t q = 0; q < kw; q++) std::memcpy(&buf[((size_t)q * d_.n + c) * 4], &nr[4 * q], 4);
      }
    });
    ctx_.write(gb_, buf.data(), buf.size());
    uint32_t key[8], bnd[8];
    blake3::key_words(c_.a_seed.data(), key);
    uint8_t bb[32];
    c_.bound.to_le_bytes(bb);
    for (int i = 0; i < 8; i++) bnd[i] = load_le32(bb + 4 * i);
    ctx_.write(key_, key, 32);
    ctx_.write(bnd_, bnd, 32);
    cursor_ = 0;
    LOGD("pearl", "prepared matrices + commitment in ", (int)((now_seconds() - t0) * 1000), " ms");
  }
};

// -------------------------------------------------------- gateway client
class PearlGatewayProtocol : public StratumSession {
 public:
  PearlGatewayProtocol(const PoolEndpoint& ep, Callbacks cb) : StratumSession(ep, std::move(cb), "pearl") {
    jsonrpc2_ = true;
    idle_timeout_s_ = 60;
  }

  void submit(const Share& s) override {
    auto w = std::static_pointer_cast<const PearlWork>(s.work);
    Json job = Json::object();
    job.set("incomplete_header_bytes", base64_encode(Bytes(w->header.begin(), w->header.end())));
    job.set("target", Json::raw_number(w->target_text));
    job.set("cert_version", w->cert_version);
    Json p = Json::object();
    p.set("plain_proof", base64_encode(s.extra));
    p.set("mining_job", job);
    if (s.block_candidate) LOGN(tag_, "tile meets the network target - submitting block candidate");
    call("submitPlainProof", p, [this, s](const Json& r, const Json& e) { report_result(s, r, e); });
  }

 protected:
  void on_connected() override {
    LOGN(tag_, "connected to pearl-gateway");
    poll();
  }
  void on_notification(const std::string& method, const Json&, const Json&) override { LOGD(tag_, "ignoring ", method); }
  void on_tick() override { poll(); }

 private:
  std::string last_key_;
  bool paused_logged_ = false, cert_logged_ = false;
  bool in_flight_ = false;

  void poll() {
    if (in_flight_) return;
    in_flight_ = true;
    call("getMiningInfo", Json::object(), [this](const Json& r, const Json& e) {
      in_flight_ = false;
      if (!e.is_null()) {
        if (e["code"].is_number() && e["code"].as_text() == "-32001") {
          if (!paused_logged_) LOGW(tag_, "gateway reports mining paused (node syncing or no template)");
          paused_logged_ = true;
          return;
        }
        throw std::runtime_error("getMiningInfo failed: " + error_text(e));
      }
      paused_logged_ = false;
      handle_info(r);
    });
  }

  void handle_info(const Json& r) {
    std::string hdr = r["incomplete_header_bytes"].as_text();
    std::string tgt = r["target"].as_text();
    int cert = (int)r["cert_version"].as_u64();
    std::string key = hdr + "|" + tgt + "|" + std::to_string(cert);
    if (key == last_key_) return;
    last_key_ = key;
    if (cert < 2 || cert > 3) {
      if (!cert_logged_)
        LOGE(tag_, "gateway requires certificate version ", cert,
             "; this miner produces int7 PlainProofs for versions 2 and 3 only");
      cert_logged_ = true;
      return;
    }
    Bytes h = base64_decode(hdr);
    if (h.size() != 76) throw std::runtime_error("incomplete_header_bytes must be 76 bytes");
    auto w = std::make_shared<PearlWork>();
    std::memcpy(w->header.data(), h.data(), 76);
    w->target = U256::from_dec(tgt);
    w->target_text = tgt;
    w->cert_version = cert;
    w->job_id = to_hex(h.data() + 68, 8);  // timestamp + nbits
    w->share_difficulty = target_difficulty(w->target);
    LOGN(tag_, "new job ", w->job_id, " cert v", cert, " diff ", w->share_difficulty);
    cb_.on_work(w);
  }
};

// ------------------------------------------------------------ self test
bool pearl_self_test(const ocl::DeviceInfo* dev, std::string& rep) {
  Report r;
  auto rp = Pattern::from_list(rows_list()), cp = Pattern::from_list(cols_list());
  r.check(rp.to_bytes() == std::array<uint8_t, 6>{7, 1, 0, 0, 0, 0} && cp.to_bytes() == std::array<uint8_t, 6>{0, 1, 3, 31, 0, 0},
          "periodic pattern serialization (rows [0,8], 64-column production pattern)");
  r.check(rp.to_list() == rows_list() && cp.to_list() == cols_list() && cp.period() == 256 && rp.period() == 16,
          "pattern list roundtrip");
  {
    int vr = 0, vc = 0;
    for (uint32_t o = 0; o < 256; o++) { vr += rp.offset_is_valid(o); vc += cp.offset_is_valid(o); }
    r.check(vr == 128 && vc == 4 && cp.offset_is_valid(6) && !cp.offset_is_valid(1), "valid tile offsets");
  }
  {
    const char* a = "pearl/cert-v3/noise-seed/A";
    const char* b = "pearl/cert-v3/noise-seed/B";
    r.check(std::memcmp(b3(a, strlen(a)).data(), SALT_A, 32) == 0 && std::memcmp(b3(b, strlen(b)).data(), SALT_B, 32) == 0,
            "cert-v3 seed salts = blake3(label)");
  }
  r.check(nbits_to_target(0x1d00ffff).to_hex_be() ==
              "00000000ffff0000000000000000000000000000000000000000000000000000",
          "compact nbits decoding");
  {
    bool ok = true;
    Digest32 key;
    random_bytes(key.data(), 32);
    for (size_t chunks : {2, 3, 5, 6, 7, 8, 33}) {
      Bytes data(chunks * CHUNK);
      random_bytes(data.data(), data.size());
      MerkleTree t;
      t.build(data.data(), data.size(), key);
      ok &= t.root == blake3_hash(data.data(), data.size(), key.data());
      std::set<uint64_t> sel;
      for (int i = 0; i < 3; i++) sel.insert(random_u64() % chunks);
      MultiProof p = multileaf_proof(t, sel);
      std::map<uint64_t, const uint8_t*> ld;
      for (uint64_t i : sel) ld[i] = data.data() + i * CHUNK;
      ok &= verify_multiproof(t.kw, ld, chunks, p.siblings, t.root);
    }
    r.check(ok, "Merkle root == keyed BLAKE3 and multi-leaf proofs verify (2..33 leaves)");
  }
  {
    // noise permutation pairs are in range and distinct
    Digest32 seed;
    random_bytes(seed.data(), 32);
    auto p = permutation_matrix(label('A'), seed, 2048, RANK);
    bool ok = true;
    for (auto& x : p) ok &= x[0] < RANK && x[1] < RANK && x[0] != x[1];
    r.check(ok, "noise permutation matrix well formed");
  }
  {
    // Real proof mined by the reference implementation (see pearl_fixture.h).
    Arr<76> hdr{};
    std::memset(hdr.data() + 4, 1, 32);
    std::memset(hdr.data() + 36, 2, 32);
    store_le32(hdr.data() + 68, 0x66666666);
    store_le32(hdr.data() + 72, 0x1D2FFFFF);
    Bytes fx(PEARL_FIXTURE_PROOF, PEARL_FIXTURE_PROOF + sizeof PEARL_FIXTURE_PROOF);
    bool ok = false;
    std::string why;
    try {
      ProofView v = parse_plain_proof(fx);
      VerifyResult res = verify_plain_proof(hdr, v, false, nbits_to_target(0x1D2FFFFF));
      ok = U256::from_le_bytes(res.hash.data(), 32) <= res.bound && v.m == 6144 && v.rank == 64;
      if (!ok) why = " (jackpot hash above bound)";
      // corrupting one matrix byte must break the commitment
      Bytes bad = fx;
      bad[bad.size() - 100] ^= 1;
      bool rejected = false;
      try {
        ProofView bv = parse_plain_proof(bad);
        VerifyResult br = verify_plain_proof(hdr, bv, false, nbits_to_target(0x1D2FFFFF));
        rejected = !(U256::from_le_bytes(br.hash.data(), 32) <= br.bound);
      } catch (const std::exception&) {
        rejected = true;
      }
      r.check(rejected, "corrupted reference proof is rejected");
    } catch (const std::exception& e) {
      why = std::string(" (") + e.what() + ")";
    }
    r.check(ok, "reference PlainProof fixture verifies: bincode, Merkle, seeds, noise, jackpot" + why);
  }
  if (dev) {
    ocl::Context ctx(*dev);
    AlgoOptions o;
    o.params["pearl.m"] = "32";
    o.params["pearl.n"] = "512";
    o.params["pearl.k"] = "2304";  // 18 rank slices: transcript slots wrap
    PearlWorker wk(ctx, o, dims_from(o, false));
    auto w = std::make_shared<PearlWork>();
    random_bytes(w->header.data(), 76);
    store_le32(w->header.data() + 72, 0x1d00ffff);
    w->target = U256::max().shr(32).div_u64(128 * 2304);  // hash < 2^224 wins
    w->target_text = w->target.to_dec();
    w->share_difficulty = target_difficulty(w->target);
    w->cert_version = 3;
    wk.set_work(w);
    std::vector<uint32_t> gpu;
    wk.debug_hashes(gpu);
    bool all = true;
    uint32_t groups = (uint32_t)(gpu.size() / (TILES_PER_GROUP * 8));
    for (uint32_t g = 0; g < groups && all; g++)
      for (uint32_t t = 0; t < TILES_PER_GROUP; t++) {
        Digest32 h = tile_hash(wk.commitment(), wk.dims(), wk.A(), wk.BT(), tile_rows(g / wk.col_blocks(), t / 4),
                               tile_cols(g % wk.col_blocks(), t % 4));
        for (int i = 0; i < 8; i++) all &= load_le32(h.data() + 4 * i) == gpu[((size_t)g * 32 + t) * 8 + i];
      }
    r.check(all, "GPU jackpot transcript hashes match CPU for all " + std::to_string(groups * 32) + " tiles");
    // Search with an easy bound: wins must verify and produce a proof.
    w->target = U256::max().shr(4).div_u64(128 * 2304);  // ~1/16 tiles win
    w->target_text = w->target.to_dec();
    wk.set_work(w);
    std::vector<Share> shares;
    wk.run_batch(shares);
    wk.run_batch(shares);
    bool proofs = !shares.empty();
    for (auto& s : shares) {
      try {
        VerifyResult v = verify_plain_proof(w->header, parse_plain_proof(s.extra), true, w->target);
        proofs &= U256::from_le_bytes(v.hash.data(), 32) <= v.bound && Bytes(v.hash.begin(), v.hash.end()) == s.hash;
      } catch (const std::exception&) {
        proofs = false;
      }
    }
    r.check(proofs, "search finds CPU-verified tiles and builds PlainProofs (" + std::to_string(shares.size()) + ")");
  }
  rep = r.out.str();
  return r.ok;
}

AlgorithmInfo* make_pearl() {
  auto* a = new AlgorithmInfo;
  a->name = "pearl";
  a->aliases = {"prl", "pearl-pouw"};
  a->coin = "PRL";
  a->description = "Pearl proof-of-useful-work (noisy int7 GEMM, via pearl-gateway)";
  a->unit = "tiles/s";
  a->url_schemes = {"pearl"};
  a->create_worker = [](ocl::Context& c, const AlgoOptions& o) {
    return std::make_unique<PearlWorker>(c, o, dims_from(o, c.device().is_gpu()));
  };
  a->create_protocol = [](const PoolEndpoint& ep, const AlgoOptions&, Protocol::Callbacks cb) {
    return std::make_unique<PearlGatewayProtocol>(ep, std::move(cb));
  };
  a->benchmark_work = [](const AlgoOptions&) {
    auto w = std::make_shared<PearlWork>();
    random_bytes(w->header.data(), 76);
    store_le32(w->header.data() + 72, 0x1d00ffff);
    w->target = nbits_to_target(0x1d00ffff);
    w->target_text = w->target.to_dec();
    w->share_difficulty = 1;
    w->job_id = "bench";
    return w;
  };
  a->self_test = pearl_self_test;
  return a;
}

}  // namespace
OPAL_REGISTER_ALGORITHM(make_pearl);
}  // namespace opal
