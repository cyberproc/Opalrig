#include "miner/algorithm.h"

#include <algorithm>
#include <cctype>

namespace opal {

static std::vector<const AlgorithmInfo*>& registry() {
  static std::vector<const AlgorithmInfo*> r;
  return r;
}

static std::string lower(std::string s) {
  for (auto& c : s) c = (char)std::tolower((unsigned char)c);
  return s;
}

void AlgorithmRegistry::add(const AlgorithmInfo* a) { registry().push_back(a); }

const AlgorithmInfo* AlgorithmRegistry::find(const std::string& name) {
  std::string n = lower(name);
  for (auto* a : registry()) {
    if (lower(a->name) == n) return a;
    for (auto& al : a->aliases)
      if (lower(al) == n) return a;
  }
  return nullptr;
}

std::vector<const AlgorithmInfo*> AlgorithmRegistry::all() {
  auto v = registry();
  std::sort(v.begin(), v.end(), [](auto* x, auto* y) { return x->name < y->name; });
  return v;
}

}  // namespace opal
