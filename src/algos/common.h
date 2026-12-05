#pragma once
// Helpers shared by algorithm implementations.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "core/log.h"
#include "miner/algorithm.h"
#include "ocl/device.h"

namespace opal {

// Global work size for nonce-search kernels. `intensity` follows the
// common miner convention: global size = 2^intensity work items.
inline size_t batch_size(const ocl::Context& ctx, const AlgoOptions& o, int gpu_log2, int cpu_log2 = 12) {
  if (o.intensity > 0) return (size_t)1 << std::min(32, (int)o.intensity);
  return (size_t)1 << (ctx.device().is_gpu() ? gpu_log2 : cpu_log2);
}

inline size_t pick_worksize(const ocl::Context& ctx, const AlgoOptions& o, size_t def) {
  size_t ws = o.worksize > 0 ? (size_t)o.worksize : def;
  return std::min(ws, ctx.device().max_wg_size ? ctx.device().max_wg_size : ws);
}

// Device-side result list layout: uint32 count, then MAX_RESULTS entries.
constexpr uint32_t MAX_RESULTS = 32;

// Small test report builder used by self tests.
struct Report {
  std::ostringstream out;
  bool ok = true;
  void check(bool cond, const std::string& what) {
    out << "  " << (cond ? "ok   " : "FAIL ") << what << "\n";
    ok &= cond;
  }
  void note(const std::string& s) { out << "  ..   " << s << "\n"; }
};

inline std::string algo_agent() { return std::string("OpalRig/") + OPALRIG_VERSION; }

// difficulty-1 target used by bitcoin-style stratum pools: 0xFFFF << 208.
inline double diff_from_hash_be(const uint8_t* hash32) {
  double h = 0;
  for (int i = 0; i < 32; i++) h = h * 256.0 + hash32[i];
  if (h <= 0) return 1e300;
  return (65535.0 * std::ldexp(1.0, 208)) / h;
}

}  // namespace opal
