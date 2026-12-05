#include "core/util.h"

#include <cstdio>
#include <mutex>
#include <random>

namespace opal {

std::string to_hex(const uint8_t* p, size_t n) {
  static const char* d = "0123456789abcdef";
  std::string s(n * 2, '0');
  for (size_t i = 0; i < n; i++) {
    s[2 * i] = d[p[i] >> 4];
    s[2 * i + 1] = d[p[i] & 15];
  }
  return s;
}

static int hexval(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

Bytes from_hex(const std::string& in) {
  std::string s = in;
  if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s = s.substr(2);
  if (s.size() % 2) throw std::invalid_argument("odd-length hex string");
  Bytes out(s.size() / 2);
  for (size_t i = 0; i < out.size(); i++) {
    int hi = hexval(s[2 * i]), lo = hexval(s[2 * i + 1]);
    if (hi < 0 || lo < 0) throw std::invalid_argument("invalid hex string");
    out[i] = uint8_t(hi << 4 | lo);
  }
  return out;
}

static const char* B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string base64_encode(const Bytes& b) {
  std::string out;
  out.reserve((b.size() + 2) / 3 * 4);
  size_t i = 0;
  for (; i + 2 < b.size(); i += 3) {
    uint32_t v = (b[i] << 16) | (b[i + 1] << 8) | b[i + 2];
    out += B64[v >> 18]; out += B64[(v >> 12) & 63]; out += B64[(v >> 6) & 63]; out += B64[v & 63];
  }
  if (i + 1 == b.size()) {
    uint32_t v = b[i] << 16;
    out += B64[v >> 18]; out += B64[(v >> 12) & 63]; out += "==";
  } else if (i + 2 == b.size()) {
    uint32_t v = (b[i] << 16) | (b[i + 1] << 8);
    out += B64[v >> 18]; out += B64[(v >> 12) & 63]; out += B64[(v >> 6) & 63]; out += '=';
  }
  return out;
}

Bytes base64_decode(const std::string& s) {
  int map[256];
  for (int& m : map) m = -1;
  for (int i = 0; i < 64; i++) map[(uint8_t)B64[i]] = i;
  map[(uint8_t)'-'] = 62; map[(uint8_t)'_'] = 63;  // url-safe variants
  Bytes out;
  uint32_t acc = 0;
  int bits = 0;
  for (char c : s) {
    if (c == '=' || c == '\n' || c == '\r' || c == ' ') continue;
    int v = map[(uint8_t)c];
    if (v < 0) throw std::invalid_argument("invalid base64");
    acc = (acc << 6) | v;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(uint8_t(acc >> bits));
    }
  }
  return out;
}

static std::mutex g_rng_mutex;
static std::mt19937_64& rng() {
  static std::mt19937_64 r([] {
    std::random_device rd;
    return ((uint64_t)rd() << 32) ^ rd() ^ (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count();
  }());
  return r;
}

uint64_t random_u64() {
  std::lock_guard<std::mutex> l(g_rng_mutex);
  return rng()();
}

void random_bytes(uint8_t* p, size_t n) {
  std::lock_guard<std::mutex> l(g_rng_mutex);
  for (size_t i = 0; i < n; i += 8) {
    uint64_t v = rng()();
    for (size_t j = 0; j < 8 && i + j < n; j++) p[i + j] = uint8_t(v >> (8 * j));
  }
}

std::string format_hashrate(double hps, const std::string& unit) {
  static const char* pre[] = {"", "K", "M", "G", "T", "P", "E"};
  int i = 0;
  while (hps >= 1000.0 && i < 6) { hps /= 1000.0; i++; }
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.2f %s%s", hps, pre[i], unit.c_str());
  return buf;
}

std::string trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return "";
  size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : s) {
    if (c == sep) { out.push_back(cur); cur.clear(); }
    else cur += c;
  }
  out.push_back(cur);
  return out;
}

bool starts_with(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }

}  // namespace opal
