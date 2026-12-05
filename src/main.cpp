// OpalRig - multi-algorithm OpenCL GPU miner.
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "core/log.h"
#include "core/util.h"
#include "miner/algorithm.h"
#include "miner/miner.h"
#include "net/connection.h"
#include "ocl/device.h"

using namespace opal;

static Miner* g_miner = nullptr;
static void on_signal(int) {
  if (g_miner) g_miner->stop();
}

static void usage() {
  std::printf(
      "OpalRig %s - multi-algorithm OpenCL GPU miner\n\n"
      "Usage: opalrig -a <algo> -o <url> -u <wallet.worker> [-p <pass>] [options]\n\n"
      "Pool:\n"
      "  -a, --algo <name>            algorithm (see --list-algos)\n"
      "  -o, --url <url>              pool url; repeat -o/-u/-p for failover pools\n"
      "                               stratum+tcp://host:port  stratum+ssl://host:port\n"
      "                               pearl+tcp://127.0.0.1:8337  pearl+unix:///tmp/pearlgw.sock\n"
      "  -u, --user <user>            wallet / login (applies to the preceding -o)\n"
      "  -p, --pass <pass>            password (default x)\n"
      "      --retry-pause <s>        seconds between reconnects (default 5)\n\n"
      "Devices:\n"
      "  -d, --opencl-devices <list>  comma separated device indices (default: all GPUs)\n"
      "  -i, --intensity <list>       per-device intensity (algorithm specific scale, default auto)\n"
      "      --worksize <n>           OpenCL work-group size override\n"
      "      --opencl-allow-cpu       also use OpenCL CPU devices (testing)\n"
      "      --algo-param k=v         algorithm specific option (repeatable, see README)\n\n"
      "Misc:\n"
      "      --benchmark [seconds]    mine synthetic work without a pool\n"
      "      --self-test              verify CPU references and GPU kernels, then exit\n"
      "      --list-devices           list OpenCL devices\n"
      "      --list-algos             list supported algorithms\n"
      "      --print-time <s>         stats interval (default 30)\n"
      "      --api-port <port>        JSON stats on http://127.0.0.1:<port>/\n"
      "      --log-file <path>        also log to file\n"
      "      --no-color               plain log output\n"
      "      --debug                  verbose (protocol traffic)\n"
      "  -h, --help\n",
      OPALRIG_VERSION);
}

static void list_algos() {
  std::printf("%-12s %-10s %-10s %s\n", "ALGORITHM", "COIN", "UNIT", "DESCRIPTION");
  for (auto* a : AlgorithmRegistry::all()) {
    std::string al;
    for (auto& x : a->aliases) al += (al.empty() ? " (aliases: " : ", ") + x;
    if (!al.empty()) al += ")";
    std::printf("%-12s %-10s %-10s %s%s\n", a->name.c_str(), a->coin.c_str(), a->unit.c_str(), a->description.c_str(), al.c_str());
  }
}

static int list_devices() {
  auto devs = ocl::list_devices();
  if (devs.empty()) {
    std::printf("No OpenCL devices found. Install your GPU vendor's OpenCL runtime (AMD ROCm/Adrenalin, NVIDIA driver).\n");
    return 1;
  }
  for (auto& d : devs)
    std::printf("#%d  %-40s %s  bus %s  %u CUs  %.1f GiB (max alloc %.1f GiB)  [%s] %s\n", d.index, d.name.c_str(),
                d.is_gpu() ? "GPU" : "CPU", d.pci_bus < 0 ? "--" : (std::to_string(d.pci_bus)).c_str(), d.compute_units,
                d.global_mem / 1073741824.0, d.max_alloc / 1073741824.0, d.platform_name.c_str(),
                d.driver_version.c_str());
  return 0;
}

static std::vector<double> parse_doubles(const std::string& s) {
  std::vector<double> v;
  for (auto& x : split(s, ',')) if (!trim(x).empty()) v.push_back(std::stod(x));
  return v;
}

int main(int argc, char** argv) {
  MinerConfig cfg;
  std::string algo;
  std::vector<std::string> urls, users, passes;
  bool self_test = false;
  std::vector<std::string> args(argv + 1, argv + argc);
  try {
    for (size_t i = 0; i < args.size(); i++) {
      std::string a = args[i];
      std::string val;
      size_t eq = a.find('=');
      bool has_inline = a.rfind("--", 0) == 0 && eq != std::string::npos && a.substr(0, eq) != "--algo-param";
      if (has_inline) { val = a.substr(eq + 1); a = a.substr(0, eq); }
      auto next = [&]() -> std::string {
        if (has_inline) return val;
        if (i + 1 >= args.size()) throw std::invalid_argument("missing value for " + a);
        return args[++i];
      };
      if (a == "-h" || a == "--help") { usage(); return 0; }
      else if (a == "-a" || a == "--algo" || a == "--algorithm") algo = next();
      else if (a == "-o" || a == "--url") { urls.push_back(next()); users.push_back(""); passes.push_back("x"); }
      else if (a == "-u" || a == "--user") { if (users.empty()) { users.push_back(""); urls.push_back(""); passes.push_back("x"); } users.back() = next(); }
      else if (a == "-p" || a == "--pass") { if (passes.empty()) { passes.push_back("x"); urls.push_back(""); users.push_back(""); } passes.back() = next(); }
      else if (a == "-d" || a == "--opencl-devices") { for (auto& x : split(next(), ',')) cfg.devices.push_back(std::stoi(x)); }
      else if (a == "-i" || a == "--intensity") cfg.intensities = parse_doubles(next());
      else if (a == "--worksize") cfg.opts.worksize = std::stoi(next());
      else if (a == "--opencl-allow-cpu") cfg.allow_cpu_devices = true;
      else if (a == "--algo-param") {
        std::string kv = (args[i].find('=') != std::string::npos && args[i].rfind("--algo-param=", 0) == 0) ? args[i].substr(13) : next();
        size_t e = kv.find('=');
        if (e == std::string::npos) throw std::invalid_argument("--algo-param expects key=value");
        cfg.opts.params[kv.substr(0, e)] = kv.substr(e + 1);
      }
      else if (a == "--benchmark") {
        cfg.benchmark = true;
        if (has_inline) cfg.benchmark_seconds = std::stoi(val);
        else if (i + 1 < args.size() && !args[i + 1].empty() && isdigit((unsigned char)args[i + 1][0])) cfg.benchmark_seconds = std::stoi(args[++i]);
      }
      else if (a == "--self-test") self_test = true;
      else if (a == "--list-devices" || a == "--print-devices") return list_devices();
      else if (a == "--list-algos" || a == "--print-algos") { list_algos(); return 0; }
      else if (a == "--print-time") cfg.stats_interval = std::max(1, std::stoi(next()));
      else if (a == "--api-port") cfg.api_port = std::stoi(next());
      else if (a == "--retry-pause") cfg.retry_pause = std::stoi(next());
      else if (a == "--log-file") set_log_file(next());
      else if (a == "--no-color") set_log_color(false);
      else if (a == "--debug") set_log_level(LogLevel::Debug);
      else throw std::invalid_argument("unknown option " + a + " (see --help)");
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }

  if (self_test) {
    std::vector<ocl::DeviceInfo> devs;
    try { devs = ocl::list_devices(); } catch (...) {}
    const ocl::DeviceInfo* dev = nullptr;
    if (!cfg.devices.empty()) {
      if (cfg.devices[0] < (int)devs.size()) dev = &devs[cfg.devices[0]];
    } else {
      for (auto& d : devs) if (d.is_gpu() || cfg.allow_cpu_devices) { dev = &d; break; }
    }
    if (dev) std::printf("self-test on OpenCL device #%d %s\n", dev->index, dev->name.c_str());
    else std::printf("no OpenCL device selected: CPU reference checks only\n");
    bool all_ok = true;
    for (auto* a : AlgorithmRegistry::all()) {
      if (!algo.empty() && AlgorithmRegistry::find(algo) != a) continue;
      std::string report;
      bool ok = false;
      try { ok = a->self_test(dev, report); } catch (const std::exception& e) { report += std::string("  exception: ") + e.what() + "\n"; }
      std::printf("[%s] %s\n%s", ok ? "PASS" : "FAIL", a->name.c_str(), report.c_str());
      all_ok &= ok;
    }
    return all_ok ? 0 : 1;
  }

  if (algo.empty()) {
    usage();
    std::fprintf(stderr, "\nerror: no algorithm given (-a)\n");
    return 1;
  }
  cfg.algo = AlgorithmRegistry::find(algo);
  if (!cfg.algo) {
    std::fprintf(stderr, "error: unknown algorithm '%s'\n", algo.c_str());
    list_algos();
    return 1;
  }
  if (!cfg.benchmark) {
    if (urls.empty() || urls[0].empty()) {
      std::fprintf(stderr, "error: no pool url given (-o), or use --benchmark\n");
      return 1;
    }
    for (size_t i = 0; i < urls.size(); i++) {
      try {
        PoolEndpoint ep = parse_pool_url(urls[i]);
        ep.user = users[i];
        ep.pass = passes[i];
        bool scheme_ok = false;
        for (auto& s : cfg.algo->url_schemes) scheme_ok |= s == ep.scheme;
        if (!scheme_ok) {
          std::string ok;
          for (auto& s : cfg.algo->url_schemes) ok += " " + s + "://";
          throw std::invalid_argument("algorithm " + cfg.algo->name + " supports:" + ok);
        }
        cfg.pools.push_back(ep);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "error: pool %s: %s\n", urls[i].c_str(), e.what());
        return 1;
      }
    }
  }

  LOGN("opalrig", "OpalRig ", OPALRIG_VERSION, "  algorithm ", cfg.algo->name, " (", cfg.algo->coin, ")");
  Miner miner(cfg);
  g_miner = &miner;
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  int rc = miner.run();
  g_miner = nullptr;
  return rc;
}
