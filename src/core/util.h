#pragma once
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace opal {

using Bytes = std::vector<uint8_t>;
template <size_t N> using Arr = std::array<uint8_t, N>;

std::string to_hex(const uint8_t* p, size_t n);
inline std::string to_hex(const Bytes& b) { return to_hex(b.data(), b.size()); }
template <size_t N> std::string to_hex(const Arr<N>& a) { return to_hex(a.data(), N); }

// Throws std::invalid_argument on malformed input. Accepts optional 0x prefix.
Bytes from_hex(const std::string& s);
template <size_t N> Arr<N> from_hex_fixed(const std::string& s) {
  Bytes b = from_hex(s);
  if (b.size() != N) throw std::invalid_argument("hex field has wrong length: " + s);
  Arr<N> a;
  std::memcpy(a.data(), b.data(), N);
  return a;
}

std::string base64_encode(const Bytes& b);
Bytes base64_decode(const std::string& s);

inline uint32_t load_le32(const uint8_t* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); }
inline uint64_t load_le64(const uint8_t* p) { return (uint64_t)load_le32(p) | ((uint64_t)load_le32(p + 4) << 32); }
inline uint32_t load_be32(const uint8_t* p) { return ((uint32_t)p[0] << 24) | (p[1] << 16) | (p[2] << 8) | p[3]; }
inline uint64_t load_be64(const uint8_t* p) { return ((uint64_t)load_be32(p) << 32) | load_be32(p + 4); }
inline void store_le32(uint8_t* p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = uint8_t(v >> (8 * i)); }
inline void store_le64(uint8_t* p, uint64_t v) { for (int i = 0; i < 8; i++) p[i] = uint8_t(v >> (8 * i)); }
inline void store_be32(uint8_t* p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = uint8_t(v >> (24 - 8 * i)); }
inline void store_be64(uint8_t* p, uint64_t v) { for (int i = 0; i < 8; i++) p[i] = uint8_t(v >> (56 - 8 * i)); }

inline double now_seconds() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// Cryptographically-unimportant randomness (nonce start points, worker tags).
uint64_t random_u64();
void random_bytes(uint8_t* p, size_t n);

std::string format_hashrate(double hps, const std::string& unit = "H/s");
std::string trim(const std::string& s);
std::vector<std::string> split(const std::string& s, char sep);
bool starts_with(const std::string& s, const std::string& p);

}  // namespace opal
