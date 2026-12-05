#pragma once
#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "miner/algorithm.h"
#include "ocl/device.h"

namespace opal {

struct MinerConfig {
  const AlgorithmInfo* algo = nullptr;
  std::vector<PoolEndpoint> pools;
  std::vector<int> devices;          // global OpenCL device indices; empty = all GPUs
  bool allow_cpu_devices = false;    // allow OpenCL CPU devices (testing)
  AlgoOptions opts;
  std::vector<double> intensities;   // per selected device (optional)
  bool benchmark = false;
  int benchmark_seconds = 0;         // 0 = until interrupted
  int stats_interval = 30;
  int api_port = 0;
  int retry_pause = 5;
};

class JobManager {
 public:
  void publish(std::shared_ptr<Work> w);
  void clear();
  std::shared_ptr<const Work> current() const;

 private:
  mutable std::mutex m_;
  std::shared_ptr<const Work> cur_;
  uint64_t seq_ = 0;
};

class HashMeter {
 public:
  void add(uint64_t hashes);
  // Marks the start of the first batch (called before mining starts).
  void begin() { std::lock_guard<std::mutex> lk(m_); if (start_ == 0) last_ = now_seconds(); }
  double rate(double window_s) const;
  uint64_t total() const { return total_; }

 private:
  double start_ = 0, last_ = 0;
  mutable std::mutex m_;
  std::deque<std::pair<double, uint64_t>> samples_;
  uint64_t total_ = 0;
};

class Miner {
 public:
  explicit Miner(MinerConfig cfg);
  ~Miner();
  int run();  // blocks until stop() or benchmark end; returns exit code
  void stop();

 private:
  struct DeviceSlot {
    ocl::DeviceInfo info;
    HashMeter meter;
    std::atomic<uint64_t> found{0};
    std::atomic<bool> alive{true};
    std::string status;
    std::thread thread;
  };
  MinerConfig cfg_;
  JobManager jobs_;
  std::atomic<bool> stop_{false};
  std::vector<std::unique_ptr<DeviceSlot>> slots_;
  std::thread pool_thread_, api_thread_;
  std::mutex proto_mutex_;
  Protocol* proto_ = nullptr;
  std::atomic<uint64_t> accepted_{0}, rejected_{0}, submitted_{0};
  double start_time_ = 0;
  std::string current_pool_;

  void device_loop(DeviceSlot* slot, size_t idx);
  void pool_loop();
  void api_loop();
  void submit(const Share& s);
  void print_stats();
  std::string summary_json();
};

}  // namespace opal
