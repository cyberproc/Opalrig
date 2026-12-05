#include "miner/miner.h"

#include <chrono>
#include <cmath>
#include <sstream>

#include "core/json.h"
#include "core/log.h"

#ifndef _WIN32
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace opal {

// ---------------------------------------------------------------- JobManager
void JobManager::publish(std::shared_ptr<Work> w) {
  std::lock_guard<std::mutex> lk(m_);
  w->seq = ++seq_;
  cur_ = std::move(w);
}
void JobManager::clear() {
  std::lock_guard<std::mutex> lk(m_);
  cur_.reset();
}
std::shared_ptr<const Work> JobManager::current() const {
  std::lock_guard<std::mutex> lk(m_);
  return cur_;
}

// ----------------------------------------------------------------- HashMeter
void HashMeter::add(uint64_t h) {
  std::lock_guard<std::mutex> lk(m_);
  double now = now_seconds();
  if (start_ == 0) start_ = last_ ? last_ : now;
  last_ = now;
  samples_.emplace_back(now, h);
  total_ += h;
  while (!samples_.empty() && now - samples_.front().first > 600) samples_.pop_front();
}
double HashMeter::rate(double window) const {
  std::lock_guard<std::mutex> lk(m_);
  if (samples_.empty()) return 0;
  double now = now_seconds();
  uint64_t sum = 0;
  for (auto it = samples_.rbegin(); it != samples_.rend(); ++it) {
    if (now - it->first > window) break;
    sum += it->second;
  }
  // Each sample is a batch that ended at its timestamp; the first batch
  // started at start_, so early on the denominator is the time mined so far.
  double span = std::min(window, now - start_);
  return span > 0 ? sum / span : 0;
}

// --------------------------------------------------------------------- Miner
Miner::Miner(MinerConfig cfg) : cfg_(std::move(cfg)) {}
Miner::~Miner() { stop(); }

void Miner::stop() {
  stop_ = true;
  std::lock_guard<std::mutex> lk(proto_mutex_);
  if (proto_) proto_->close();
}

void Miner::submit(const Share& s) {
  if (cfg_.benchmark) {
    accepted_++;
    return;
  }
  std::lock_guard<std::mutex> lk(proto_mutex_);
  if (!proto_) {
    LOGW("miner", "share found while disconnected, dropped");
    return;
  }
  submitted_++;
  try {
    proto_->submit(s);
  } catch (const std::exception& e) {
    LOGW("miner", "submit failed: ", e.what());
  }
}

void Miner::device_loop(DeviceSlot* slot, size_t idx) {
  const auto& dev = slot->info;
  std::string tag = "gpu" + std::to_string(dev.index);
  AlgoOptions opts = cfg_.opts;
  if (idx < cfg_.intensities.size()) opts.intensity = cfg_.intensities[idx];
  else if (!cfg_.intensities.empty()) opts.intensity = cfg_.intensities.back();
  int failures = 0;
  while (!stop_) {
    try {
      ocl::Context ctx(dev);
      std::unique_ptr<DeviceWorker> worker = cfg_.algo->create_worker(ctx, opts);
      LOGI(tag, dev.name, ": ", cfg_.algo->name, " initialised");
      uint64_t seen = 0;
      std::vector<Share> shares;
      while (!stop_) {
        auto w = jobs_.current();
        if (!w) {
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
          continue;
        }
        if (w->seq != seen) {
          worker->set_work(w);
          seen = w->seq;
          slot->status = worker->status();
          slot->meter.begin();
        }
        shares.clear();
        uint64_t h = worker->run_batch(shares);
        slot->meter.add(h);
        failures = 0;
        for (auto& s : shares) {
          s.device = dev.index;
          slot->found++;
          LOGN(tag, "share found: job ", s.work->job_id, " diff ", s.difficulty,
               s.block_candidate ? "  ** block candidate **" : "");
          submit(s);
        }
      }
    } catch (const std::exception& e) {
      failures++;
      LOGE(tag, "device error: ", e.what());
      if (failures >= 5) {
        LOGE(tag, "too many failures, disabling device");
        slot->alive = false;
        return;
      }
      for (int i = 0; i < 50 && !stop_; i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  }
}

void Miner::pool_loop() {
  size_t idx = 0;
  int failures = 0;
  while (!stop_) {
    const PoolEndpoint& ep = cfg_.pools[idx];
    Protocol::Callbacks cb;
    cb.on_work = [this](std::shared_ptr<Work> w) {
      LOGI("pool", "new job ", w->job_id, w->share_difficulty > 0 ? " diff " : "",
           w->share_difficulty > 0 ? std::to_string(w->share_difficulty) : "");
      jobs_.publish(std::move(w));
    };
    cb.on_result = [this](const Share& s, bool ok, const std::string& reason) {
      if (ok) {
        accepted_++;
        LOGN("pool", "accepted (", accepted_.load(), "/", rejected_.load(), ") diff ", s.difficulty);
      } else {
        rejected_++;
        LOGW("pool", "rejected (", accepted_.load(), "/", rejected_.load(), "): ", reason);
      }
    };
    try {
      std::unique_ptr<Protocol> p = cfg_.algo->create_protocol(ep, cfg_.opts, cb);
      {
        std::lock_guard<std::mutex> lk(proto_mutex_);
        proto_ = p.get();
        current_pool_ = ep.url;
      }
      p->run(stop_);
      std::lock_guard<std::mutex> lk(proto_mutex_);
      proto_ = nullptr;
    } catch (const std::exception& e) {
      {
        std::lock_guard<std::mutex> lk(proto_mutex_);
        proto_ = nullptr;
      }
      if (stop_) break;
      LOGW("pool", ep.url, ": ", e.what());
      failures++;
    }
    jobs_.clear();
    if (stop_) break;
    if (failures >= 2 && cfg_.pools.size() > 1) {
      idx = (idx + 1) % cfg_.pools.size();
      failures = 0;
      LOGI("pool", "switching to ", cfg_.pools[idx].url);
    }
    for (int i = 0; i < cfg_.retry_pause * 10 && !stop_; i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

void Miner::print_stats() {
  double total10 = 0, total60 = 0;
  for (auto& s : slots_) {
    double r10 = s->meter.rate(10), r60 = s->meter.rate(60);
    total10 += r10;
    total60 += r60;
    LOGI("stats", "GPU#", s->info.index, " ", s->info.name, "  ", format_hashrate(r10, cfg_.algo->unit), " (60s ",
         format_hashrate(r60, cfg_.algo->unit), ")  found ", s->found.load(), s->alive ? "" : "  [DISABLED]",
         s->status.empty() ? "" : "  " + s->status);
  }
  LOGN("stats", "total ", format_hashrate(total10, cfg_.algo->unit), " (60s ", format_hashrate(total60, cfg_.algo->unit),
       ")  shares ", accepted_.load(), "/", rejected_.load(), cfg_.benchmark ? " (benchmark)" : "");
}

std::string Miner::summary_json() {
  Json j = Json::object();
  j.set("miner", std::string("OpalRig/") + OPALRIG_VERSION);
  j.set("algorithm", cfg_.algo->name);
  j.set("unit", cfg_.algo->unit);
  j.set("uptime", (int64_t)(now_seconds() - start_time_));
  {
    std::lock_guard<std::mutex> lk(proto_mutex_);
    j.set("pool", current_pool_);
    j.set("connected", proto_ != nullptr);
  }
  Json shares = Json::object();
  shares.set("accepted", accepted_.load());
  shares.set("rejected", rejected_.load());
  j.set("shares", shares);
  Json gpus = Json::array();
  double total = 0;
  for (auto& s : slots_) {
    Json g = Json::object();
    g.set("index", s->info.index);
    g.set("name", s->info.name);
    g.set("bus", s->info.pci_bus);
    g.set("hashrate", s->meter.rate(60));
    g.set("found", s->found.load());
    g.set("alive", s->alive.load());
    total += s->meter.rate(60);
    gpus.push(g);
  }
  j.set("hashrate", total);
  j.set("devices", gpus);
  return j.dump();
}

void Miner::api_loop() {
#ifndef _WIN32
  int s = ::socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons((uint16_t)cfg_.api_port);
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (bind(s, (sockaddr*)&a, sizeof a) != 0 || listen(s, 8) != 0) {
    LOGW("api", "cannot listen on 127.0.0.1:", cfg_.api_port);
    ::close(s);
    return;
  }
  LOGI("api", "stats API on http://127.0.0.1:", cfg_.api_port, "/");
  while (!stop_) {
    pollfd p{s, POLLIN, 0};
    if (poll(&p, 1, 250) <= 0) continue;
    int c = accept(s, nullptr, nullptr);
    if (c < 0) continue;
    char buf[1024];
    pollfd pc{c, POLLIN, 0};
    if (poll(&pc, 1, 1000) > 0) (void)!recv(c, buf, sizeof buf, 0);
    std::string body = summary_json();
    std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: " +
                       std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    (void)!send(c, resp.data(), resp.size(), MSG_NOSIGNAL);
    ::close(c);
  }
  ::close(s);
#endif
}

int Miner::run() {
  start_time_ = now_seconds();
  auto all = ocl::list_devices();
  if (cfg_.devices.empty()) {
    for (auto& d : all)
      if (d.is_gpu() || cfg_.allow_cpu_devices) cfg_.devices.push_back(d.index);
  }
  for (int idx : cfg_.devices) {
    if (idx < 0 || idx >= (int)all.size()) {
      LOGE("miner", "no OpenCL device #", idx, " (use --list-devices)");
      return 1;
    }
    auto slot = std::make_unique<DeviceSlot>();
    slot->info = all[idx];
    slots_.push_back(std::move(slot));
  }
  if (slots_.empty()) {
    LOGE("miner", "no usable OpenCL GPU found (use --list-devices; --opencl-allow-cpu for CPU OpenCL)");
    return 1;
  }
  if (cfg_.benchmark) {
    LOGN("miner", "benchmark mode: ", cfg_.algo->name, " with synthetic work");
    auto w = cfg_.algo->benchmark_work(cfg_.opts);
    w->job_id = "bench";
    jobs_.publish(w);
  } else {
    pool_thread_ = std::thread([this] { pool_loop(); });
  }
  for (size_t i = 0; i < slots_.size(); i++) {
    DeviceSlot* s = slots_[i].get();
    s->thread = std::thread([this, s, i] { device_loop(s, i); });
  }
  if (cfg_.api_port > 0) api_thread_ = std::thread([this] { api_loop(); });

  double last_stats = now_seconds();
  while (!stop_) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    double now = now_seconds();
    if (now - last_stats >= cfg_.stats_interval) {
      last_stats = now;
      print_stats();
    }
    if (cfg_.benchmark && cfg_.benchmark_seconds > 0 && now - start_time_ >= cfg_.benchmark_seconds) break;
    bool any_alive = false;
    for (auto& s : slots_) any_alive |= s->alive.load();
    if (!any_alive) {
      LOGE("miner", "all devices failed");
      stop();
      break;
    }
  }
  print_stats();
  stop();
  for (auto& s : slots_)
    if (s->thread.joinable()) s->thread.join();
  if (pool_thread_.joinable()) pool_thread_.join();
  if (api_thread_.joinable()) api_thread_.join();
  bool any_alive = false;
  for (auto& s : slots_) any_alive |= s->alive.load();
  return any_alive ? 0 : 2;
}

}  // namespace opal
