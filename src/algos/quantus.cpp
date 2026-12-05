// Quantus Network (QTC) - QPoW (Poseidon2 over Goldilocks).
//
// Spec: Quantus-Network/chain qpow-math::get_nonce_hash / is_valid_nonce
//   hash   = qp_poseidon_core::hash_squeeze_twice(mining_hash[32] || nonce[64])
//   valid  = U512::from_big_endian(hash) < U512::MAX / difficulty
//
// Pools (SRBMiner-compatible) speak an XMRig-style JSON protocol:
//   login  -> {id, job:{job_id, mining_hash, target, difficulty, extranonce}}
//   job    <- {clean_jobs, job:{...}}           (or params == job)
//   submit -> {id, job_id, nonce: <64-byte hex starting with extranonce>}
#include <cstring>

#include "algos/common.h"
#include "core/bigint.h"
#include "core/json.h"
#include "crypto/hashes.h"
#include "net/stratum.h"

namespace opal {
namespace {

struct QuantusWork : Work {
  Arr<32> mining_hash{};
  U512 target;
  Bytes extranonce;  // nonce prefix assigned by the pool (usually 4 bytes)
};

U512 quantus_hash(const Arr<32>& header, const Arr<64>& nonce) {
  uint8_t in[96];
  std::memcpy(in, header.data(), 32);
  std::memcpy(in + 32, nonce.data(), 64);
  auto h = poseidon2::hash_squeeze_twice(in, 96);
  return U512::from_be_bytes(h.data(), 64);
}

// Absorbs mining hash + high nonce half on the CPU (2 permutations).
void quantus_midstate(const Arr<32>& header, const uint8_t nonce_hi[32], uint64_t mid[12]) {
  uint8_t blk[64];
  std::memcpy(blk, header.data(), 32);
  std::memcpy(blk + 32, nonce_hi, 32);
  for (int i = 0; i < 12; i++) mid[i] = 0;
  for (int b = 0; b < 2; b++) {
    for (int i = 0; i < 8; i++) mid[i] = poseidon2::add(mid[i], load_le32(blk + 32 * b + 4 * i));
    poseidon2::permute(mid);
  }
}

class QuantusWorker : public DeviceWorker {
 public:
  QuantusWorker(ocl::Context& ctx, const AlgoOptions& o) : ctx_(ctx) {
    prog_ = ctx.build("quantus.cl");
    k_ = prog_.kernel("quantus_search");
    mid_ = ctx.alloc(12 * 8, CL_MEM_READ_ONLY);
    lo_ = ctx.alloc(6 * 4, CL_MEM_READ_ONLY);
    res_ = ctx.alloc((2 + 2 * MAX_RESULTS) * 4);
    batch_ = batch_size(ctx, o, 22, 12);
    ws_ = pick_worksize(ctx, o, 256);
    batch_ = (batch_ + ws_ - 1) / ws_ * ws_;
  }

  void set_work(const std::shared_ptr<const Work>& w) override {
    work_ = std::static_pointer_cast<const QuantusWork>(w);
    // nonce = extranonce || random || 8-byte big-endian counter
    random_bytes(nonce_.data(), 56);
    size_t en = std::min<size_t>(work_->extranonce.size(), 56);
    std::memcpy(nonce_.data(), work_->extranonce.data(), en);
    uint64_t mid[12];
    quantus_midstate(work_->mining_hash, nonce_.data(), mid);
    ctx_.write(mid_, mid, sizeof mid);
    uint32_t lo[6];
    for (int i = 0; i < 6; i++) lo[i] = load_le32(nonce_.data() + 32 + 4 * i);
    ctx_.write(lo_, lo, sizeof lo);
    counter_ = 0;
    target_top_ = work_->target.top64();
  }

  uint64_t run_batch(std::vector<Share>& out) override {
    ctx_.fill_zero(res_, 4);
    k_.arg(0, mid_).arg(1, lo_).arg(2, (cl_ulong)counter_).arg(3, (cl_ulong)target_top_).arg(4, res_);
    ctx_.run(k_, batch_, ws_);
    uint32_t res[2 + 2 * MAX_RESULTS];
    ctx_.read(res_, res, sizeof res);
    uint32_t n = std::min(res[0], MAX_RESULTS);
    for (uint32_t i = 0; i < n; i++) {
      uint64_t c = res[2 + 2 * i] | ((uint64_t)res[3 + 2 * i] << 32);
      Arr<64> nonce = nonce_;
      store_be64(nonce.data() + 56, c);
      U512 h = quantus_hash(work_->mining_hash, nonce);
      if (!(h < work_->target)) continue;  // GPU pre-filter only compares the top 64 bits
      Share s;
      s.work = work_;
      s.nonce.assign(nonce.begin(), nonce.end());
      uint8_t hb[64];
      h.to_be_bytes(hb);
      s.hash.assign(hb, hb + 64);
      s.difficulty = U512::max().to_double() / std::max(h.to_double(), 1.0);
      out.push_back(std::move(s));
    }
    counter_ += batch_;
    return batch_;
  }

 private:
  ocl::Context& ctx_;
  ocl::Program prog_;
  ocl::Kernel k_;
  ocl::Buffer mid_, lo_, res_;
  size_t batch_, ws_;
  std::shared_ptr<const QuantusWork> work_;
  Arr<64> nonce_{};
  uint64_t counter_ = 0, target_top_ = 0;
};

// ------------------------------------------------------------- protocol
class QuantusProtocol : public StratumSession {
 public:
  QuantusProtocol(const PoolEndpoint& ep, Callbacks cb) : StratumSession(ep, std::move(cb), "quantus") { jsonrpc2_ = true; }

  void submit(const Share& s) override {
    Json p = Json::object();
    p.set("id", session_id_);
    p.set("job_id", s.work->job_id);
    p.set("nonce", to_hex(s.nonce));
    call("submit", p, [this, s](const Json& r, const Json& e) { report_result(s, r, e); });
  }

 protected:
  void on_connected() override {
    Json p = Json::object();
    p.set("login", ep_.user);
    p.set("pass", ep_.pass.empty() ? "x" : ep_.pass);
    p.set("agent", algo_agent());
    p.set("algo", Json::array({Json("quantus")}));
    call("login", p, [this](const Json& r, const Json& e) {
      if (!e.is_null()) throw std::runtime_error("login failed: " + error_text(e));
      session_id_ = r["id"].as_text();
      LOGN(tag_, "logged in as ", ep_.user);
      if (r["job"].is_object()) handle_job(r["job"]);
    });
  }

  void on_notification(const std::string& method, const Json& params, const Json&) override {
    if (method == "job") {
      if (params["job"].is_object()) handle_job(params["job"]);
      else handle_job(params);
    } else {
      LOGD(tag_, "ignoring ", method);
    }
  }

  void on_tick() override {
    if (!session_id_.empty() && now_seconds() - last_keepalive_ > 60) {
      last_keepalive_ = now_seconds();
      Json p = Json::object();
      p.set("id", session_id_);
      call("keepalived", p);
    }
  }

 private:
  std::string session_id_;
  double last_keepalive_ = now_seconds();

  void handle_job(const Json& j) {
    auto w = std::make_shared<QuantusWork>();
    w->job_id = j["job_id"].as_text();
    w->mining_hash = from_hex_fixed<32>(j["mining_hash"].as_text());
    std::string en = j["extranonce"].as_text();
    if (!en.empty()) w->extranonce = from_hex(en);
    double diff = j["difficulty"].is_null() ? 0 : j["difficulty"].as_double();
    if (!j["target"].is_null() && !j["target"].as_text().empty()) {
      w->target = U512::from_hex(j["target"].as_text());
    } else if (diff > 0) {
      w->target = U512::max().div_u64((uint64_t)diff);
    } else {
      throw std::runtime_error("job without target/difficulty");
    }
    w->share_difficulty = diff > 0 ? diff : U512::max().to_double() / std::max(w->target.to_double(), 1.0);
    cb_.on_work(w);
  }
};

// ------------------------------------------------------------ self test
bool quantus_self_test(const ocl::DeviceInfo* dev, std::string& rep) {
  Report r;
  // Golden vectors from quantus-miner pow-core NONCE_HASH_KVS.
  Arr<32> h0{};
  Arr<64> n0{};
  r.check(quantus_hash(h0, n0).to_hex_be() ==
              "8e64e3d8e0f38f882e8501f9e525df0a95d2e91e9cfc32c9248d756fb07780e2f8fdca2c5a54441e6fcd8d774a5f6aae72f36d1c76bc19f691a0d4f6c607e8cc",
          "CPU get_nonce_hash golden vector");
  if (dev) {
    ocl::Context ctx(*dev);
    ocl::Program prog = ctx.build("quantus.cl");
    ocl::Kernel k = prog.kernel("quantus_hash_dbg");
    Arr<32> hdr;
    Arr<64> nonce;
    random_bytes(hdr.data(), 32);
    random_bytes(nonce.data(), 64);
    uint64_t mid[12];
    quantus_midstate(hdr, nonce.data(), mid);
    uint32_t lo[6];
    for (int i = 0; i < 6; i++) lo[i] = load_le32(nonce.data() + 32 + 4 * i);
    const size_t N = 64;
    uint64_t start = load_be64(nonce.data() + 56);
    auto bmid = ctx.alloc(sizeof mid), blo = ctx.alloc(sizeof lo), bout = ctx.alloc(N * 64);
    ctx.write(bmid, mid, sizeof mid);
    ctx.write(blo, lo, sizeof lo);
    k.arg(0, bmid).arg(1, blo).arg(2, (cl_ulong)start).arg(3, bout);
    ctx.run(k, N);
    std::vector<uint64_t> out(N * 8);
    ctx.read(bout, out.data(), N * 64);
    bool all = true;
    for (size_t i = 0; i < N; i++) {
      Arr<64> nn = nonce;
      store_be64(nn.data() + 56, start + i);
      uint8_t gpu[64];
      for (int f = 0; f < 8; f++) store_le64(gpu + 8 * f, out[i * 8 + f]);
      U512 g = U512::from_be_bytes(gpu, 64);
      all &= g == quantus_hash(hdr, nn);
    }
    r.check(all, "GPU kernel matches CPU for 64 nonces");
    // search kernel end to end: easy target must yield valid shares
    AlgoOptions o;
    o.intensity = 10;
    QuantusWorker wk(ctx, o);
    auto w = std::make_shared<QuantusWork>();
    w->mining_hash = hdr;
    w->extranonce = {0xde, 0xad, 0xbe, 0xef};
    w->target = U512::max().div_u64(256);
    wk.set_work(w);
    std::vector<Share> shares;
    wk.run_batch(shares);
    bool valid = !shares.empty();
    for (auto& s : shares) {
      Arr<64> nn;
      std::memcpy(nn.data(), s.nonce.data(), 64);
      valid &= quantus_hash(hdr, nn) < w->target && s.nonce[0] == 0xde && s.nonce[3] == 0xef;
    }
    r.check(valid, "search kernel finds valid, extranonce-prefixed shares (" + std::to_string(shares.size()) + ")");
  }
  rep = r.out.str();
  return r.ok;
}

AlgorithmInfo* make_quantus() {
  auto* a = new AlgorithmInfo;
  a->name = "quantus";
  a->aliases = {"qtc", "qpow"};
  a->coin = "QTC";
  a->description = "Quantus Network QPoW (Poseidon2/Goldilocks)";
  a->unit = "H/s";
  a->url_schemes = {"stratum"};
  a->create_worker = [](ocl::Context& c, const AlgoOptions& o) { return std::make_unique<QuantusWorker>(c, o); };
  a->create_protocol = [](const PoolEndpoint& ep, const AlgoOptions&, Protocol::Callbacks cb) {
    return std::make_unique<QuantusProtocol>(ep, std::move(cb));
  };
  a->benchmark_work = [](const AlgoOptions&) {
    auto w = std::make_shared<QuantusWork>();
    random_bytes(w->mining_hash.data(), 32);
    w->target = U512::max().div_u64(1ULL << 32);
    w->share_difficulty = 4294967296.0;
    return w;
  };
  a->self_test = quantus_self_test;
  return a;
}

}  // namespace
OPAL_REGISTER_ALGORITHM(make_quantus);
}  // namespace opal
