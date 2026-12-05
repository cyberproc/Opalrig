#pragma once
// ============================================================================
//  Algorithm plug-in interface
// ============================================================================
//  Every algorithm lives in one file under src/algos/ (plus its OpenCL kernel
//  under kernels/) and registers itself with OPAL_REGISTER_ALGORITHM. To add
//  a new algorithm you provide:
//
//    * a Work subclass       - what a pool job means for this algorithm
//    * a DeviceWorker        - uploads work to one GPU and runs nonce batches,
//                              re-verifying every candidate on the CPU
//    * a Protocol            - how to talk to its pools (usually a small
//                              subclass of StratumSession in net/stratum.h)
//    * benchmark work + a self test (CPU reference vs known vectors and
//      GPU-vs-CPU parity)
//
//  Nothing else in the miner needs to change. See README.md "Adding an
//  algorithm".
// ============================================================================
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/util.h"

namespace opal {
namespace ocl {
class Context;
struct DeviceInfo;
}  // namespace ocl

// A unit of work handed from a protocol to the GPU workers.
struct Work {
  virtual ~Work() = default;
  std::string job_id;
  uint64_t seq = 0;          // assigned by the miner when published
  double share_difficulty = 0;  // for display / accounting
  bool clean = true;
};

// A solution found by a worker, already verified on the CPU.
struct Share {
  std::shared_ptr<const Work> work;
  Bytes nonce;          // algorithm-defined encoding
  Bytes extra;          // algorithm-defined extra payload (e.g. Pearl proof)
  Bytes hash;           // PoW hash, for logging
  double difficulty = 0;  // achieved difficulty (display only)
  bool block_candidate = false;
  int device = -1;
};

// Free-form per-algorithm tuning: --algo-param key=value, -i intensity.
struct AlgoOptions {
  double intensity = 0;  // 0 = auto
  int worksize = 0;      // 0 = auto
  std::map<std::string, std::string> params;
  std::string get(const std::string& k, const std::string& def) const {
    auto it = params.find(k);
    return it == params.end() ? def : it->second;
  }
  long long get_int(const std::string& k, long long def) const {
    auto it = params.find(k);
    return it == params.end() ? def : std::stoll(it->second);
  }
};

class DeviceWorker {
 public:
  virtual ~DeviceWorker() = default;
  // New (or re-sent) work. Called from the worker's own thread.
  virtual void set_work(const std::shared_ptr<const Work>& w) = 0;
  // Runs one batch on the device and appends any CPU-verified shares.
  // Returns the number of hashes (or attempts) performed.
  virtual uint64_t run_batch(std::vector<Share>& out) = 0;
  // Optional: a short device-specific status line (e.g. DAG size).
  virtual std::string status() const { return ""; }
};

struct PoolEndpoint {
  std::string url, scheme, host, path;  // path: unix socket path
  int port = 0;
  bool tls = false;
  std::string user, pass, worker;
};

// Client side of a pool / node protocol for one connection attempt.
class Protocol {
 public:
  struct Callbacks {
    std::function<void(std::shared_ptr<Work>)> on_work;
    std::function<void(const Share&, bool accepted, const std::string& reason)> on_result;
  };
  virtual ~Protocol() = default;
  // Connects and processes messages until disconnected or `stop` is set.
  // Throws on connection/protocol errors.
  virtual void run(std::atomic<bool>& stop) = 0;
  // Thread-safe; may be called from any worker thread.
  virtual void submit(const Share& s) = 0;
  // Closes the connection so run() returns promptly.
  virtual void close() = 0;
};

struct AlgorithmInfo {
  std::string name;
  std::vector<std::string> aliases;
  std::string coin;
  std::string description;
  std::string unit = "H/s";
  std::vector<std::string> url_schemes;  // accepted pool URL schemes

  std::function<std::unique_ptr<DeviceWorker>(ocl::Context&, const AlgoOptions&)> create_worker;
  std::function<std::unique_ptr<Protocol>(const PoolEndpoint&, const AlgoOptions&, Protocol::Callbacks)> create_protocol;
  std::function<std::shared_ptr<Work>(const AlgoOptions&)> benchmark_work;
  // dev == nullptr => CPU-only checks.
  std::function<bool(const ocl::DeviceInfo* dev, std::string& report)> self_test;
};

class AlgorithmRegistry {
 public:
  static void add(const AlgorithmInfo* a);
  static const AlgorithmInfo* find(const std::string& name);
  static std::vector<const AlgorithmInfo*> all();
};

struct AlgorithmRegistrar {
  explicit AlgorithmRegistrar(const AlgorithmInfo* a) { AlgorithmRegistry::add(a); }
};
#define OPAL_REGISTER_ALGORITHM(factory_fn) \
  static ::opal::AlgorithmRegistrar opal_algo_registrar_##factory_fn(factory_fn())

}  // namespace opal
