// Ergo (ERG) - Autolykos v2.
//
// Spec: ergoplatform/ergo ergo-core AutolykosPowScheme (calcN,
// hitForVersion2ForMessage, genIndexes, genElement) + its test vectors.
// Stratum (ErgoStratumServer / pool convention):
//   subscribe -> [subs, extranonce1, extranonce2_size]
//   notify    =  [job, height, msg, "", "", version, b, "", clean]
//   submit    =  [user, job, extranonce2, "", nonce]   nonce = en1||en2 (8 bytes)
// The share target is `b` from mining.notify (pools pre-scale it).
#include <cstring>

#include "algos/common.h"
#include "core/bigint.h"
#include "core/json.h"
#include "crypto/hashes.h"
#include "net/stratum.h"

namespace opal {
namespace {

constexpr uint32_t kNBase = 1u << 26;
constexpr uint32_t kIncreaseStart = 600 * 1024;
constexpr uint32_t kIncreasePeriod = 50 * 1024;
constexpr uint32_t kNMaxHeight = 4198400;

uint32_t calc_n(uint32_t height) {
  height = std::min(height, kNMaxHeight);
  if (height < kIncreaseStart) return kNBase;
  uint32_t iters = (height - kIncreaseStart) / kIncreasePeriod + 1;
  uint64_t n = kNBase;
  for (uint32_t i = 0; i < iters; i++) n = n / 100 * 105;
  return (uint32_t)n;
}

struct ErgoWork : Work {
  Arr<32> msg{};
  uint32_t height = 0;
  uint32_t n_override = 0;  // tests only
  U256 target;
  Bytes extranonce1;
  size_t extranonce2_size = 4;
  uint32_t n() const { return n_override ? n_override : calc_n(height); }
};

// elem(j) = blake2b256(j BE4 || h BE4 || M)[1..32], as a 31-byte BE value.
void gen_element(uint32_t j, uint32_t h, uint8_t out31[31]) {
  static const Bytes M = [] {
    Bytes m(8192);
    for (int i = 0; i < 1024; i++) store_be64(m.data() + 8 * i, (uint64_t)i);
    return m;
  }();
  uint8_t pre[8];
  store_be32(pre, j);
  store_be32(pre + 4, h);
  Blake2b b(32);
  b.update(pre, 8);
  b.update(M.data(), M.size());
  uint8_t d[32];
  b.final(d);
  std::memcpy(out31, d + 1, 31);
}

U256 ergo_hit(const Arr<32>& msg, const uint8_t nonce[8], uint32_t h, uint32_t N) {
  uint8_t buf[71], d[32];
  std::memcpy(buf, msg.data(), 32);
  std::memcpy(buf + 32, nonce, 8);
  blake2b(d, 32, buf, 40);
  uint32_t i = (uint32_t)(load_be64(d + 24) % N);
  gen_element(i, h, buf);
  std::memcpy(buf + 31, msg.data(), 32);
  std::memcpy(buf + 63, nonce, 8);
  uint8_t hb[35];
  blake2b(hb, 32, buf, 71);
  hb[32] = hb[0]; hb[33] = hb[1]; hb[34] = hb[2];
  U256 f;
  for (int k = 0; k < 32; k++) {
    uint8_t e[31];
    gen_element(load_be32(hb + k) % N, h, e);
    f.add_overflow(U256::from_be_bytes(e, 31));
  }
  uint8_t fb[32];
  f.to_be_bytes(fb);
  blake2b(d, 32, fb, 32);
  return U256::from_be_bytes(d, 32);
}

class ErgoWorker : public DeviceWorker {
 public:
  ErgoWorker(ocl::Context& ctx, const AlgoOptions& o) : ctx_(ctx) {
    prog_ = ctx.build("autolykos2.cl");
    build_ = prog_.kernel("ergo_build_table");
    search_ = prog_.kernel("ergo_search");
    msg_ = ctx.alloc(32, CL_MEM_READ_ONLY);
    res_ = ctx.alloc((2 + 2 * MAX_RESULTS) * 4);
    batch_ = batch_size(ctx, o, 22, 10);
    ws_ = pick_worksize(ctx, o, 64);
    batch_ = (batch_ + ws_ - 1) / ws_ * ws_;
  }

  void set_work(const std::shared_ptr<const Work>& w) override {
    work_ = std::static_pointer_cast<const ErgoWork>(w);
    if (work_->height != table_height_ || work_->n() != table_n_) build_table(work_->height, work_->n());
    ctx_.write(msg_, work_->msg.data(), 32);
    // nonce = extranonce1 || extranonce2 (big-endian u64); random start
    size_t en1 = std::min<size_t>(work_->extranonce1.size(), 8);
    uint64_t prefix = 0;
    for (size_t i = 0; i < en1; i++) prefix = prefix << 8 | work_->extranonce1[i];
    int free_bits = 64 - 8 * (int)en1;
    span_ = free_bits >= 64 ? ~0ULL : ((1ULL << free_bits) - 1);
    base_ = free_bits >= 64 ? 0 : prefix << free_bits;
    counter_ = random_u64() & span_ & ~0xFFFFFFFFULL;  // leave 2^32 headroom per job
  }

  uint64_t run_batch(std::vector<Share>& out) override {
    ctx_.fill_zero(res_, 4);
    uint64_t nonce0 = base_ | (counter_ & span_);
    set_tables(search_);
    search_.arg(5, msg_).arg(6, (cl_ulong)nonce0).arg(7, (cl_uint)table_n_).arg(8, (cl_ulong)work_->target.top64()).arg(9, res_);
    ctx_.run(search_, batch_, ws_);
    uint32_t res[2 + 2 * MAX_RESULTS];
    ctx_.read(res_, res, sizeof res);
    for (uint32_t i = 0; i < std::min(res[0], MAX_RESULTS); i++) {
      uint64_t nonce = res[2 + 2 * i] | ((uint64_t)res[3 + 2 * i] << 32);
      uint8_t nb[8];
      store_be64(nb, nonce);
      U256 hit = ergo_hit(work_->msg, nb, work_->height, table_n_);
      if (!(hit < work_->target)) continue;
      Share s;
      s.work = work_;
      s.nonce.assign(nb, nb + 8);
      size_t en1 = std::min<size_t>(work_->extranonce1.size(), 8);
      s.extra.assign(nb + en1, nb + 8);  // extranonce2
      uint8_t hb[32];
      hit.to_be_bytes(hb);
      s.hash.assign(hb, hb + 32);
      s.difficulty = work_->share_difficulty;
      out.push_back(std::move(s));
    }
    counter_ += batch_;
    return batch_;
  }

  // Self-test helper: raw hit values for `count` consecutive nonces.
  std::vector<U256> debug_hits(uint64_t nonce0, size_t count) {
    ocl::Kernel k = prog_.kernel("ergo_hit_dbg");
    set_tables(k);
    ocl::Buffer out = ctx_.alloc(count * 32);
    k.arg(5, msg_).arg(6, (cl_ulong)nonce0).arg(7, (cl_uint)table_n_).arg(8, out);
    ctx_.run(k, count);
    std::vector<uint64_t> w(count * 4);
    ctx_.read(out, w.data(), count * 32);
    std::vector<U256> hits(count);
    for (size_t i = 0; i < count; i++) {
      uint8_t b[32];
      for (int j = 0; j < 4; j++) store_le64(b + 8 * j, w[i * 4 + j]);
      hits[i] = U256::from_be_bytes(b, 32);
    }
    return hits;
  }

  std::string status() const override {
    return "N=" + std::to_string(table_n_) + " (" + std::to_string((uint64_t)table_n_ * 32 >> 20) + " MiB)";
  }

 private:
  ocl::Context& ctx_;
  ocl::Program prog_;
  ocl::Kernel build_, search_;
  ocl::Buffer msg_, res_;
  ocl::Buffer tables_[4];
  uint32_t chunk_ = 0, table_n_ = 0, table_height_ = ~0u;
  size_t batch_, ws_;
  std::shared_ptr<const ErgoWork> work_;
  uint64_t base_ = 0, span_ = 0, counter_ = 0;

  void set_tables(ocl::Kernel& k) {
    for (int i = 0; i < 4; i++) k.arg(i, tables_[i] ? tables_[i] : tables_[0]);
    k.arg(4, (cl_uint)chunk_);
  }

  void build_table(uint32_t height, uint32_t n) {
    const auto& dev = ctx_.device();
    uint64_t bytes = (uint64_t)n * 32;
    if (bytes + (64ull << 20) > dev.global_mem)
      throw std::runtime_error("Autolykos2 table needs " + std::to_string(bytes >> 20) + " MiB but " + dev.name + " has " +
                               std::to_string(dev.global_mem >> 20) + " MiB");
    if (n != table_n_) {
      for (auto& t : tables_) t.reset();
      uint64_t max_alloc = dev.max_alloc ? dev.max_alloc : bytes;
      uint64_t per = std::max<uint64_t>((bytes + 3) / 4, std::min<uint64_t>(bytes, max_alloc)) / 32;
      if ((uint64_t)per * 4 < n) throw std::runtime_error("device max allocation too small for the Autolykos2 table");
      chunk_ = (uint32_t)per;
      for (uint32_t c = 0; c * (uint64_t)chunk_ < n; c++) {
        uint64_t cnt = std::min<uint64_t>(chunk_, n - (uint64_t)c * chunk_);
        tables_[c] = ctx_.alloc(cnt * 32);
      }
      table_n_ = n;
    }
    double t0 = now_seconds();
    set_tables(build_);
    const uint32_t step = 1u << 20;
    for (uint32_t start = 0; start < n; start += step) {
      uint32_t cnt = std::min(step, n - start);
      size_t global = (cnt + 63) / 64 * 64;
      build_.arg(5, (cl_uint)start).arg(6, (cl_uint)n).arg(7, (cl_uint)height);
      ctx_.run(build_, global, 64);
    }
    ctx_.finish();
    table_height_ = height;
    LOGI("ergo", "built table for height ", height, " (N=", n, ", ", bytes >> 20, " MiB) in ", now_seconds() - t0, " s");
  }
};

// ------------------------------------------------------------- protocol
class ErgoProtocol : public StratumSession {
 public:
  ErgoProtocol(const PoolEndpoint& ep, const AlgoOptions& o, Callbacks cb) : StratumSession(ep, std::move(cb), "ergo") {
    multiply_ = o.get("ergo.diff-mode", "notify") == "multiply";
    n_override_ = (uint32_t)o.get_int("ergo.n", 0);  // testing against mock pools only
  }

  void submit(const Share& s) override {
    Json p = Json::array({Json(ep_.user), Json(s.work->job_id), Json(to_hex(s.extra)), Json(""), Json(to_hex(s.nonce))});
    call("mining.submit", p, [this, s](const Json& r, const Json& e) { report_result(s, r, e); });
  }

 protected:
  void on_connected() override {
    call("mining.subscribe", Json::array({Json(algo_agent())}), [this](const Json& r, const Json& e) {
      if (!e.is_null() || !r.is_array()) throw std::runtime_error("subscribe failed: " + error_text(e));
      extranonce1_ = from_hex(r[1].as_text());
      extranonce2_size_ = r.size() > 2 ? (size_t)r[2].as_u64() : 8 - extranonce1_.size();
      if (extranonce1_.size() + extranonce2_size_ != 8)
        LOGW(tag_, "unexpected extranonce sizes ", extranonce1_.size(), "+", extranonce2_size_);
      call("mining.authorize", Json::array({Json(ep_.user), Json(ep_.pass)}), [this](const Json& r2, const Json& e2) {
        if (!e2.is_null() || (r2.is_bool() && !r2.as_bool())) throw std::runtime_error("authorization failed: " + error_text(e2));
        LOGN(tag_, "authorized as ", ep_.user);
      });
    });
  }

  void on_notification(const std::string& method, const Json& p, const Json&) override {
    if (method == "mining.set_difficulty") {
      difficulty_ = p[0].as_double();
    } else if (method == "mining.notify") {
      auto w = std::make_shared<ErgoWork>();
      w->job_id = p[0].as_text();
      w->height = (uint32_t)p[1].as_u64();
      w->msg = from_hex_fixed<32>(p[2].as_text());
      U256 b = U256::parse(p[6].as_text());
      if (multiply_ && difficulty_ != 1) {
        bool of = false;
        b = b.mul_u64((uint64_t)difficulty_, &of);
        if (of) b = U256::max();
      }
      w->target = b;
      w->clean = p.size() > 8 ? p[8].as_bool() : true;
      w->extranonce1 = extranonce1_;
      w->extranonce2_size = extranonce2_size_;
      w->n_override = n_override_;
      // Ergo "difficulty" as shown by pools: q / b, with q ~ 2^256
      w->share_difficulty = std::ldexp(1.0, 256) / std::max(b.to_double(), 1.0);
      cb_.on_work(w);
    } else if (method == "mining.set_extranonce") {
      extranonce1_ = from_hex(p[0].as_text());
    }
  }

 private:
  Bytes extranonce1_;
  size_t extranonce2_size_ = 4;
  double difficulty_ = 1;
  bool multiply_ = false;
  uint32_t n_override_ = 0;
};

// ------------------------------------------------------------ self test
bool ergo_self_test(const ocl::DeviceInfo* dev, std::string& rep) {
  Report r;
  r.check(calc_n(600 * 1024) == 70464240 && calc_n(650 * 1024) == 73987410 && calc_n(788400) == 81571035 &&
              calc_n(4198400) == 2143944600 && calc_n(41984000) == 2143944600 && calc_n(500000) == kNBase,
          "calcN matches ergo-core vectors");
  // ergo-core AutolykosPowSchemeSpec: height 614400 test vector
  Arr<32> msg = from_hex_fixed<32>("548c3e602a8f36f8f2738f5f643b02425038044d98543a51cabaa9785e7e864f");
  uint8_t nonce[8];
  store_be64(nonce, 0x3105);
  U256 hit = ergo_hit(msg, nonce, 614400, calc_n(614400));
  r.check(hit.to_hex_be() == "0002fcb113fe65e5754959872dfdbffea0489bf830beb4961ddc0e9e66a1412a",
          "CPU hit matches ergo-core vector (h=614400)");
  if (dev) {
    // GPU vs CPU on a reduced table (the real one is several GiB).
    ocl::Context ctx(*dev);
    AlgoOptions o;
    o.intensity = 8;
    ErgoWorker wk(ctx, o);
    auto w = std::make_shared<ErgoWork>();
    w->msg = msg;
    w->height = 1234567;
    w->n_override = 1 << 14;
    w->extranonce1 = {0xab, 0xcd};
    w->target = U256::max().shr(5);
    wk.set_work(w);
    std::vector<Share> shares;
    wk.run_batch(shares);
    bool ok = !shares.empty();
    for (auto& s : shares) ok &= ergo_hit(msg, s.nonce.data(), w->height, w->n_override) < w->target && s.nonce[0] == 0xab;
    r.check(ok, "GPU table + search produce valid shares (" + std::to_string(shares.size()) + "/256 nonces, expect ~8)");
    // Exact parity of every hit value on the same table
    uint64_t n0 = 0xabcd000012345678ULL;
    auto hits = wk.debug_hits(n0, 64);
    bool all = true;
    for (size_t i = 0; i < hits.size(); i++) {
      uint8_t nb[8];
      store_be64(nb, n0 + i);
      all &= hits[i] == ergo_hit(msg, nb, w->height, w->n_override);
    }
    r.check(all, "GPU hit == CPU hit for 64 nonces");
  }
  rep = r.out.str();
  return r.ok;
}

AlgorithmInfo* make_ergo() {
  auto* a = new AlgorithmInfo;
  a->name = "autolykos2";
  a->aliases = {"ergo", "erg", "autolykos"};
  a->coin = "ERG";
  a->description = "Ergo Autolykos v2";
  a->unit = "H/s";
  a->url_schemes = {"stratum"};
  a->create_worker = [](ocl::Context& c, const AlgoOptions& o) { return std::make_unique<ErgoWorker>(c, o); };
  a->create_protocol = [](const PoolEndpoint& ep, const AlgoOptions& o, Protocol::Callbacks cb) {
    return std::make_unique<ErgoProtocol>(ep, o, std::move(cb));
  };
  a->benchmark_work = [](const AlgoOptions& o) {
    auto w = std::make_shared<ErgoWork>();
    random_bytes(w->msg.data(), 32);
    w->height = (uint32_t)o.get_int("ergo.height", 1700000);
    w->n_override = (uint32_t)o.get_int("ergo.n", 0);
    w->target = U256::max().shr(28);
    w->share_difficulty = 268435456.0;
    return w;
  };
  a->self_test = ergo_self_test;
  return a;
}

}  // namespace
OPAL_REGISTER_ALGORITHM(make_ergo);
}  // namespace opal
