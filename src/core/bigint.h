#pragma once
// Fixed-width unsigned integers (256/512-bit) for share targets.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "core/util.h"

namespace opal {

template <int W>  // number of 64-bit limbs, little-endian limb order
struct BigUInt {
  uint64_t w[W] = {};
  static constexpr int BYTES = W * 8;

  static BigUInt zero() { return BigUInt(); }
  static BigUInt max() { BigUInt r; for (auto& x : r.w) x = ~0ULL; return r; }
  static BigUInt from_u64(uint64_t v) { BigUInt r; r.w[0] = v; return r; }

  bool is_zero() const { for (auto x : w) if (x) return false; return true; }

  static BigUInt from_be_bytes(const uint8_t* p, size_t n) {
    if (n > (size_t)BYTES) throw std::invalid_argument("integer too large");
    BigUInt r;
    for (size_t i = 0; i < n; i++) {
      size_t bit = (n - 1 - i);
      r.w[bit / 8] |= (uint64_t)p[i] << (8 * (bit % 8));
    }
    return r;
  }
  static BigUInt from_le_bytes(const uint8_t* p, size_t n) {
    if (n > (size_t)BYTES) throw std::invalid_argument("integer too large");
    BigUInt r;
    for (size_t i = 0; i < n; i++) r.w[i / 8] |= (uint64_t)p[i] << (8 * (i % 8));
    return r;
  }
  void to_be_bytes(uint8_t* out) const {
    for (int i = 0; i < BYTES; i++) out[BYTES - 1 - i] = uint8_t(w[i / 8] >> (8 * (i % 8)));
  }
  void to_le_bytes(uint8_t* out) const {
    for (int i = 0; i < BYTES; i++) out[i] = uint8_t(w[i / 8] >> (8 * (i % 8)));
  }
  static BigUInt from_hex(const std::string& s) {
    std::string h = s;
    if (h.size() >= 2 && h[0] == '0' && (h[1] == 'x' || h[1] == 'X')) h = h.substr(2);
    if (h.size() % 2) h = "0" + h;
    Bytes b = opal::from_hex(h);
    size_t skip = 0;
    while (skip < b.size() && b.size() - skip > (size_t)BYTES && b[skip] == 0) skip++;
    return from_be_bytes(b.data() + skip, b.size() - skip);
  }
  static BigUInt from_dec(const std::string& s) {
    if (s.empty()) throw std::invalid_argument("empty decimal");
    BigUInt r;
    for (char c : s) {
      if (c < '0' || c > '9') throw std::invalid_argument("invalid decimal integer: " + s);
      bool of = false;
      r = r.mul_u64(10, &of);
      BigUInt d = from_u64(uint64_t(c - '0'));
      if (of || r.add_overflow(d)) throw std::invalid_argument("decimal integer overflow: " + s);
    }
    return r;
  }
  std::string to_hex_be() const {
    uint8_t b[BYTES];
    to_be_bytes(b);
    return opal::to_hex(b, BYTES);
  }
  std::string to_dec() const {
    if (is_zero()) return "0";
    std::string s;
    BigUInt t = *this;
    while (!t.is_zero()) {
      uint64_t rem;
      t = t.div_u64(10, &rem);
      s.insert(s.begin(), char('0' + rem));
    }
    return s;
  }

  int cmp(const BigUInt& o) const {
    for (int i = W - 1; i >= 0; i--) {
      if (w[i] < o.w[i]) return -1;
      if (w[i] > o.w[i]) return 1;
    }
    return 0;
  }
  bool operator<(const BigUInt& o) const { return cmp(o) < 0; }
  bool operator<=(const BigUInt& o) const { return cmp(o) <= 0; }
  bool operator>(const BigUInt& o) const { return cmp(o) > 0; }
  bool operator==(const BigUInt& o) const { return cmp(o) == 0; }

  // this += o, returns carry-out
  bool add_overflow(const BigUInt& o) {
    unsigned __int128 c = 0;
    for (int i = 0; i < W; i++) {
      c += (unsigned __int128)w[i] + o.w[i];
      w[i] = (uint64_t)c;
      c >>= 64;
    }
    return c != 0;
  }
  BigUInt mul_u64(uint64_t m, bool* overflow = nullptr) const {
    BigUInt r;
    unsigned __int128 c = 0;
    for (int i = 0; i < W; i++) {
      c += (unsigned __int128)w[i] * m;
      r.w[i] = (uint64_t)c;
      c >>= 64;
    }
    if (overflow) *overflow = c != 0;
    return r;
  }
  BigUInt div_u64(uint64_t d, uint64_t* rem = nullptr) const {
    if (!d) throw std::domain_error("division by zero");
    BigUInt q;
    unsigned __int128 r = 0;
    for (int i = W - 1; i >= 0; i--) {
      r = (r << 64) | w[i];
      q.w[i] = (uint64_t)(r / d);
      r %= d;
    }
    if (rem) *rem = (uint64_t)r;
    return q;
  }
  BigUInt shl(int bits) const {
    BigUInt r;
    int limbs = bits / 64, b = bits % 64;
    for (int i = W - 1; i >= limbs; i--) {
      uint64_t v = w[i - limbs] << b;
      if (b && i - limbs - 1 >= 0) v |= w[i - limbs - 1] >> (64 - b);
      r.w[i] = v;
    }
    return r;
  }
  BigUInt shr(int bits) const {
    BigUInt r;
    int limbs = bits / 64, b = bits % 64;
    for (int i = 0; i + limbs < W; i++) {
      uint64_t v = w[i + limbs] >> b;
      if (b && i + limbs + 1 < W) v |= w[i + limbs + 1] << (64 - b);
      r.w[i] = v;
    }
    return r;
  }
  double to_double() const {
    double r = 0;
    for (int i = W - 1; i >= 0; i--) r = r * 18446744073709551616.0 + (double)w[i];
    return r;
  }
  // Top 64 significant bits counted from the most significant byte of the
  // full width (used for fast GPU-side pre-filtering).
  uint64_t top64() const { return w[W - 1]; }

  // Parses a JSON-ish integer: decimal, or hex when prefixed by 0x.
  static BigUInt parse(const std::string& s) {
    if (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) return from_hex(s);
    return from_dec(s);
  }
};

using U256 = BigUInt<4>;
using U512 = BigUInt<8>;

// floor(numerator / d) for a positive real d, computed in fixed point with
// 32 fractional bits (pool difficulties are often fractional).
template <int W> BigUInt<W> div_by_double(const BigUInt<W>& num, double d) {
  if (!(d > 0)) throw std::invalid_argument("difficulty must be positive");
  // d * 2^32 must fit in 64 bits
  int shift = 32;
  while (d * std::ldexp(1.0, shift) >= 1.8e19 && shift > 0) shift--;
  uint64_t den = (uint64_t)(d * std::ldexp(1.0, shift));
  if (den == 0) return BigUInt<W>::max();
  // result = (num << shift) / den, split so nothing overflows:
  //   (num / den) << shift  +  ((num % den) << shift) / den
  uint64_t rem;
  BigUInt<W> q = num.div_u64(den, &rem);
  bool of = shift && !q.shr(W * 64 - shift).is_zero();
  BigUInt<W> qs = q.shl(shift);
  unsigned __int128 low = ((unsigned __int128)rem << shift) / den;
  BigUInt<W> add = BigUInt<W>::from_u64((uint64_t)low);
  if (of || qs.add_overflow(add)) return BigUInt<W>::max();
  return qs;
}

}  // namespace opal
