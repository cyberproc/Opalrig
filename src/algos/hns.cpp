// Handshake (HNS) - BLAKE2b + SHA3 ("hns" PoW).
//
// Spec: handshake-org/hsd lib/primitives/abstractblock.js (toPrehead,
// toSubhead, commitHash, shareHash, powHash) and lib/mining/mine.js.
// Stratum: classic mining.subscribe / authorize / notify / submit with
//   notify = [job, prevBlock, merkleRoot, witnessRoot, treeRoot, reservedRoot,
//             version, bits, time, (clean)]
//   submit = [user, job, extranonce2, time, nonce, mask]
// (layout confirmed against captured pool traffic, see self test).
#include <cstring>

#include "algos/common.h"
#include "core/bigint.h"
#include "core/json.h"
#include "crypto/hashes.h"
#include "net/stratum.h"

namespace opal {
namespace {

struct HnsWork : Work {
  Arr<32> prev{}, merkle{}, witness{}, tree{}, reserved{}, mask{};
  uint32_t version = 0, bits = 0, time = 0;
  std::string time_hex;
  Bytes extranonce1;
  size_t extranonce2_size = 4;
  U256 target;
};

void padding(const HnsWork& w, uint8_t* out, size_t n) {
  for (size_t i = 0; i < n; i++) out[i] = w.prev[i % 32] ^ w.tree[i % 32];
}

// 128-byte preheader for a given extranonce2 (nonce field left zero).
Arr<128> build_prehead(const HnsWork& w, const Bytes& n2) {
  uint8_t extranonce[24] = {0};
  size_t p = 0;
  for (uint8_t b : w.extranonce1) if (p < 24) extranonce[p++] = b;
  for (uint8_t b : n2) if (p < 24) extranonce[p++] = b;
  uint8_t sub[128];
  std::memcpy(sub, extranonce, 24);
  std::memcpy(sub + 24, w.reserved.data(), 32);
  std::memcpy(sub + 56, w.witness.data(), 32);
  std::memcpy(sub + 88, w.merkle.data(), 32);
  store_le32(sub + 120, w.version);
  store_le32(sub + 124, w.bits);
  uint8_t sub_hash[32], mask_hash[32], commit[32], buf[64];
  blake2b(sub_hash, 32, sub, 128);
  std::memcpy(buf, w.prev.data(), 32);
  std::memcpy(buf + 32, w.mask.data(), 32);
  blake2b(mask_hash, 32, buf, 64);
  std::memcpy(buf, sub_hash, 32);
  std::memcpy(buf + 32, mask_hash, 32);
  blake2b(commit, 32, buf, 64);
  Arr<128> h{};
  store_le64(h.data() + 4, w.time);
  padding(w, h.data() + 12, 20);
  std::memcpy(h.data() + 32, w.prev.data(), 32);
  std::memcpy(h.data() + 64, w.tree.data(), 32);
  std::memcpy(h.data() + 96, commit, 32);
  return h;
}

Arr<32> hns_pow(const HnsWork& w, Arr<128> head, uint32_t nonce) {
  store_le32(head.data(), nonce);
  uint8_t left[64], right[32], pad[32], buf[136];
  blake2b(left, 64, head.data(), 128);
  std::memcpy(buf, head.data(), 128);
  padding(w, buf + 128, 8);
  sha3_256(right, buf, 136);
  padding(w, pad, 32);
  std::memcpy(buf, left, 64);
  std::memcpy(buf + 64, pad, 32);
  std::memcpy(buf + 96, right, 32);
  Arr<32> out;
  blake2b(out.data(), 32, buf, 128);
  for (int i = 0; i < 32; i++) out[i] ^= w.mask[i];
  return out;
}

U256 compact_to_target(uint32_t bits) {
  uint32_t exp = bits >> 24, mant = bits & 0x007fffff;
  U256 t = U256::from_u64(mant);
  return exp <= 3 ? t.shr(8 * (3 - exp)) : t.shl(8 * (exp - 3));
}

class HnsWorker : public DeviceWorker {
 public:
  HnsWorker(ocl::Context& ctx, const AlgoOptions& o) : ctx_(ctx) {
    prog_ = ctx.build("hns.cl");
    k_ = prog_.kernel("hns_search");
    head_ = ctx.alloc(128, CL_MEM_READ_ONLY);
    pads_ = ctx.alloc(40, CL_MEM_READ_ONLY);
    mask_ = ctx.alloc(32, CL_MEM_READ_ONLY);
    res_ = ctx.alloc((1 + MAX_RESULTS) * 4);
    batch_ = std::min<size_t>(batch_size(ctx, o, 24, 12), (size_t)1 << 30);
    ws_ = pick_worksize(ctx, o, 256);
  }

  void set_work(const std::shared_ptr<const Work>& w) override {
    work_ = std::static_pointer_cast<const HnsWork>(w);
    n2_.assign(work_->extranonce2_size, 0);
    random_bytes(n2_.data(), n2_.size());
    uint8_t pads[40];
    padding(*work_, pads, 8);
    padding(*work_, pads + 8, 32);
    ctx_.write(pads_, pads, 40);
    ctx_.write(mask_, work_->mask.data(), 32);
    load_head();
  }

  uint64_t run_batch(std::vector<Share>& out) override {
    ctx_.fill_zero(res_, 4);
    k_.arg(0, head_).arg(1, pads_).arg(2, mask_).arg(3, (cl_uint)nonce_).arg(4, (cl_ulong)work_->target.top64()).arg(5, res_);
    ctx_.run(k_, batch_, ws_);
    uint32_t res[1 + MAX_RESULTS];
    ctx_.read(res_, res, sizeof res);
    for (uint32_t i = 0; i < std::min(res[0], MAX_RESULTS); i++) {
      Arr<32> h = hns_pow(*work_, head_bytes_, res[1 + i]);
      U256 v = U256::from_be_bytes(h.data(), 32);
      if (!(v <= work_->target)) continue;
      Share s;
      s.work = work_;
      s.nonce.resize(4);
      store_be32(s.nonce.data(), res[1 + i]);
      s.extra = n2_;
      s.hash.assign(h.begin(), h.end());
      s.difficulty = diff_from_hash_be(h.data());
      s.block_candidate = v <= compact_to_target(work_->bits);
      out.push_back(std::move(s));
    }
    uint64_t next = (uint64_t)nonce_ + batch_;
    if (next >= (1ULL << 32)) {  // nonce space exhausted: roll extranonce2
      for (size_t i = 0; i < n2_.size() && ++n2_[i] == 0; i++) {}
      load_head();
    } else {
      nonce_ = (uint32_t)next;
    }
    return batch_;
  }

 private:
  ocl::Context& ctx_;
  ocl::Program prog_;
  ocl::Kernel k_;
  ocl::Buffer head_, pads_, mask_, res_;
  size_t batch_, ws_;
  std::shared_ptr<const HnsWork> work_;
  Bytes n2_;
  Arr<128> head_bytes_{};
  uint32_t nonce_ = 0;

  void load_head() {
    head_bytes_ = build_prehead(*work_, n2_);
    ctx_.write(head_, head_bytes_.data(), 128);
    nonce_ = 0;
  }
};

// ------------------------------------------------------------- protocol
class HnsProtocol : public StratumSession {
 public:
  HnsProtocol(const PoolEndpoint& ep, Callbacks cb) : StratumSession(ep, std::move(cb), "hns") {}

  void submit(const Share& s) override {
    auto w = std::static_pointer_cast<const HnsWork>(s.work);
    Json p = Json::array({Json(ep_.user), Json(w->job_id), Json(to_hex(s.extra)), Json(w->time_hex), Json(to_hex(s.nonce)),
                          Json(to_hex(w->mask))});
    call("mining.submit", p, [this, s](const Json& r, const Json& e) { report_result(s, r, e); });
  }

 protected:
  void on_connected() override {
    call("mining.subscribe", Json::array({Json(algo_agent())}), [this](const Json& r, const Json& e) {
      if (!e.is_null() || !r.is_array()) throw std::runtime_error("subscribe failed: " + error_text(e));
      extranonce1_ = from_hex(r[r.size() - 2].as_text());
      size_t sz = (size_t)r[r.size() - 1].as_u64();
      // Pools report either the extranonce2 size or the full 24-byte
      // extranonce field; in the latter case use 4 bytes like other miners.
      if (sz + extranonce1_.size() > 24 || sz >= 24) sz = std::min<size_t>(4, 24 - extranonce1_.size());
      extranonce2_size_ = sz == 0 ? 4 : sz;
      call("mining.authorize", Json::array({Json(ep_.user), Json(ep_.pass)}), [this](const Json& r2, const Json& e2) {
        if (!e2.is_null() || (r2.is_bool() && !r2.as_bool())) throw std::runtime_error("authorization failed: " + error_text(e2));
        LOGN(tag_, "authorized as ", ep_.user);
      });
    });
  }

  void on_notification(const std::string& method, const Json& p, const Json&) override {
    if (method == "mining.set_difficulty") {
      difficulty_ = p[0].as_double();
      LOGI(tag_, "difficulty set to ", difficulty_);
    } else if (method == "mining.notify") {
      if (p.size() < 9) throw std::runtime_error("unexpected mining.notify layout");
      auto w = std::make_shared<HnsWork>();
      w->job_id = p[0].as_text();
      w->prev = from_hex_fixed<32>(p[1].as_text());
      w->merkle = from_hex_fixed<32>(p[2].as_text());
      w->witness = from_hex_fixed<32>(p[3].as_text());
      w->tree = from_hex_fixed<32>(p[4].as_text());
      w->reserved = from_hex_fixed<32>(p[5].as_text());
      w->version = (uint32_t)std::stoul(p[6].as_text(), nullptr, 16);
      w->bits = (uint32_t)std::stoul(p[7].as_text(), nullptr, 16);
      w->time_hex = p[8].as_text();
      w->time = (uint32_t)std::stoul(w->time_hex, nullptr, 16);
      w->clean = p.size() > 9 ? p[9].as_bool() : true;
      w->extranonce1 = extranonce1_;
      w->extranonce2_size = extranonce2_size_;
      w->share_difficulty = difficulty_;
      w->target = div_by_double(U256::from_u64(0xFFFF).shl(208), difficulty_);
      cb_.on_work(w);
    } else if (method == "mining.set_extranonce") {
      extranonce1_ = from_hex(p[0].as_text());
    }
  }

 private:
  Bytes extranonce1_;
  size_t extranonce2_size_ = 4;
  double difficulty_ = 1;
};

// ------------------------------------------------------------ self test
struct Captured {
  const char* n1;
  const char* notify[9];
  const char* n2;
  const char* ntime;
  const char* nonce;
};
// Shares accepted by live HNS pools (wincss/HandshakeStratum captures).
const Captured kCaptured[] = {
    {"0000dc72",
     {"14b1382355c0b673", "00000000000004ad18a5e8e90dfdaa283bea53fda6b0a802ec11d9586f0c67cd",
      "a9f9832d20c9ff19f0d1105f43b66843b44721d1bb01db40931ad698930a6e9f",
      "23683415b03c2a23120a805676198bb61b3a1e8e8defb4f5c56d0c6e682cfad1",
      "0000000000000000000000000000000000000000000000000000000000000000",
      "0000000000000000000000000000000000000000000000000000000000000000", "00000000", "1a083449", "5e4264a2"},
     "c92400d6", "5e4264a2", "d4c9ec4f"},
    {"02c04c54",
     {"gTvTEeyryQ", "00000000000002727e0912b2ce13c28cc347e23370c87498cdf207f187ff0f55",
      "c438bed3d40fc67a05a4a877c4e3bc6f3cda9b9f71587b38a2abdfc78188771e",
      "9ccd9f939dd1cf967af9fb9e7d8c8d178f13873db3f1e72dadc4bcc6a5ea2c79",
      "1e2b44242c8ee57154496f66e9941d20aca69a3a239cb55a622f9b5d162a53ff",
      "0000000000000000000000000000000000000000000000000000000000000000", "00000000", "1a06d8bf", "5e49aca4"},
     "a24b95bd", "5e49aca4", "2fbb6bc9"},
    {"02c05bfd",
     {"gTvmBBIuLW", "00000000000005a6d2c1716b4ce0077d06cf6d6337ac2392f9e75821183fdea8",
      "791dcae1813b2cd031208efad11c8dbc735195869e126cccd9eda08674eb0b0f",
      "2716257b59d2ec7784efa547dc9cf035b489b9349477918303952458e7bd9714",
      "1e2b44242c8ee57154496f66e9941d20aca69a3a239cb55a622f9b5d162a53ff",
      "0000000000000000000000000000000000000000000000000000000000000000", "00000000", "1a06e782", "5e49aa25"},
     "aa923a8b", "5e49aa25", "73a37ddb"},
};

HnsWork work_from_notify(const char* const n[9], const char* n1) {
  HnsWork w;
  w.prev = from_hex_fixed<32>(n[1]);
  w.merkle = from_hex_fixed<32>(n[2]);
  w.witness = from_hex_fixed<32>(n[3]);
  w.tree = from_hex_fixed<32>(n[4]);
  w.reserved = from_hex_fixed<32>(n[5]);
  w.version = (uint32_t)std::stoul(n[6], nullptr, 16);
  w.bits = (uint32_t)std::stoul(n[7], nullptr, 16);
  w.time = (uint32_t)std::stoul(n[8], nullptr, 16);
  w.extranonce1 = from_hex(n1);
  return w;
}

bool hns_self_test(const ocl::DeviceInfo* dev, std::string& rep) {
  Report r;
  for (auto& c : kCaptured) {
    HnsWork w = work_from_notify(c.notify, c.n1);
    Arr<32> h = hns_pow(w, build_prehead(w, from_hex(c.n2)), (uint32_t)std::stoul(c.nonce, nullptr, 16));
    double d = diff_from_hash_be(h.data());
    // A pool-accepted share must clear a non-trivial difficulty: a wrong
    // header layout produces a uniformly random hash (diff ~ 1e-9).
    r.check(d > 1.0, "captured pool share " + std::string(c.notify[0]) + " -> hash " + to_hex(h).substr(0, 16) +
                         "... diff " + std::to_string(d));
  }
  if (dev) {
    ocl::Context ctx(*dev);
    ocl::Program prog = ctx.build("hns.cl");
    ocl::Kernel k = prog.kernel("hns_hash_dbg");
    HnsWork w = work_from_notify(kCaptured[1].notify, kCaptured[1].n1);
    random_bytes(w.mask.data(), 32);
    Arr<128> head = build_prehead(w, from_hex(kCaptured[1].n2));
    uint8_t pads[40];
    padding(w, pads, 8);
    padding(w, pads + 8, 32);
    const size_t N = 64;
    uint32_t start = 0xfffffff0u;  // also exercises nonce wrap-around
    auto bh = ctx.alloc(128), bp = ctx.alloc(40), bm = ctx.alloc(32), bo = ctx.alloc(N * 32);
    ctx.write(bh, head.data(), 128);
    ctx.write(bp, pads, 40);
    ctx.write(bm, w.mask.data(), 32);
    k.arg(0, bh).arg(1, bp).arg(2, bm).arg(3, (cl_uint)start).arg(4, bo);
    ctx.run(k, N);
    std::vector<uint64_t> out(N * 4);
    ctx.read(bo, out.data(), N * 32);
    bool all = true;
    for (size_t i = 0; i < N; i++) {
      Arr<32> cpu = hns_pow(w, head, start + (uint32_t)i);
      uint8_t gpu[32];
      for (int j = 0; j < 4; j++) store_le64(gpu + 8 * j, out[i * 4 + j]);
      all &= std::memcmp(gpu, cpu.data(), 32) == 0;
    }
    r.check(all, "GPU kernel matches CPU for 64 nonces (random mask)");
    AlgoOptions o;
    o.intensity = 12;
    HnsWorker wk(ctx, o);
    auto sw = std::make_shared<HnsWork>(work_from_notify(kCaptured[0].notify, kCaptured[0].n1));
    sw->target = U256::max().shr(6);
    wk.set_work(sw);
    std::vector<Share> shares;
    wk.run_batch(shares);
    r.check(shares.size() > 20, "search kernel returns valid shares (" + std::to_string(shares.size()) + ")");
  }
  rep = r.out.str();
  return r.ok;
}

AlgorithmInfo* make_hns() {
  auto* a = new AlgorithmInfo;
  a->name = "hns";
  a->aliases = {"handshake", "blake2bsha3", "bl2bsha3"};  // bl2bsha3: HiveOS name
  a->coin = "HNS";
  a->description = "Handshake BLAKE2b+SHA3";
  a->unit = "H/s";
  a->url_schemes = {"stratum"};
  a->create_worker = [](ocl::Context& c, const AlgoOptions& o) { return std::make_unique<HnsWorker>(c, o); };
  a->create_protocol = [](const PoolEndpoint& ep, const AlgoOptions&, Protocol::Callbacks cb) {
    return std::make_unique<HnsProtocol>(ep, std::move(cb));
  };
  a->benchmark_work = [](const AlgoOptions&) {
    auto w = std::make_shared<HnsWork>(work_from_notify(kCaptured[0].notify, kCaptured[0].n1));
    w->target = div_by_double(U256::from_u64(0xFFFF).shl(208), 4.0);
    w->share_difficulty = 4;
    return w;
  };
  a->self_test = hns_self_test;
  return a;
}

}  // namespace
OPAL_REGISTER_ALGORITHM(make_hns);
}  // namespace opal
