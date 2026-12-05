#include "core/json.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace opal {

static const Json kNull;

Json::Json(double v) : type_(Type::Number) {
  char buf[64];
  if (std::floor(v) == v && std::fabs(v) < 1e15)
    std::snprintf(buf, sizeof buf, "%.0f", v);
  else
    std::snprintf(buf, sizeof buf, "%.17g", v);
  s_ = buf;
}

namespace {
struct Parser {
  const std::string& t;
  size_t p = 0;
  explicit Parser(const std::string& s) : t(s) {}

  [[noreturn]] void fail(const char* what) {
    throw std::runtime_error(std::string("JSON parse error: ") + what + " at offset " + std::to_string(p));
  }
  void ws() { while (p < t.size() && (t[p] == ' ' || t[p] == '\t' || t[p] == '\r' || t[p] == '\n')) p++; }
  bool lit(const char* s) {
    size_t n = std::char_traits<char>::length(s);
    if (t.compare(p, n, s) == 0) { p += n; return true; }
    return false;
  }
  static void utf8(std::string& o, uint32_t cp) {
    if (cp < 0x80) o += char(cp);
    else if (cp < 0x800) { o += char(0xC0 | (cp >> 6)); o += char(0x80 | (cp & 63)); }
    else if (cp < 0x10000) { o += char(0xE0 | (cp >> 12)); o += char(0x80 | ((cp >> 6) & 63)); o += char(0x80 | (cp & 63)); }
    else { o += char(0xF0 | (cp >> 18)); o += char(0x80 | ((cp >> 12) & 63)); o += char(0x80 | ((cp >> 6) & 63)); o += char(0x80 | (cp & 63)); }
  }
  uint32_t hex4() {
    if (p + 4 > t.size()) fail("short \\u escape");
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
      char c = t[p++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= c - '0';
      else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
      else fail("bad \\u escape");
    }
    return v;
  }
  std::string str() {
    if (t[p] != '"') fail("expected string");
    p++;
    std::string o;
    while (true) {
      if (p >= t.size()) fail("unterminated string");
      char c = t[p++];
      if (c == '"') break;
      if (c != '\\') { o += c; continue; }
      if (p >= t.size()) fail("bad escape");
      char e = t[p++];
      switch (e) {
        case '"': o += '"'; break;
        case '\\': o += '\\'; break;
        case '/': o += '/'; break;
        case 'b': o += '\b'; break;
        case 'f': o += '\f'; break;
        case 'n': o += '\n'; break;
        case 'r': o += '\r'; break;
        case 't': o += '\t'; break;
        case 'u': {
          uint32_t cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00 && lit("\\u")) {
            uint32_t lo = hex4();
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          utf8(o, cp);
          break;
        }
        default: fail("bad escape");
      }
    }
    return o;
  }
  Json value(int depth) {
    if (depth > 64) fail("nesting too deep");
    ws();
    if (p >= t.size()) fail("unexpected end");
    char c = t[p];
    if (c == '{') {
      p++;
      Json o = Json::object();
      ws();
      if (p < t.size() && t[p] == '}') { p++; return o; }
      while (true) {
        ws();
        std::string k = str();
        ws();
        if (p >= t.size() || t[p] != ':') fail("expected ':'");
        p++;
        o.set(k, value(depth + 1));
        ws();
        if (p < t.size() && t[p] == ',') { p++; continue; }
        if (p < t.size() && t[p] == '}') { p++; return o; }
        fail("expected ',' or '}'");
      }
    }
    if (c == '[') {
      p++;
      Json a = Json::array();
      ws();
      if (p < t.size() && t[p] == ']') { p++; return a; }
      while (true) {
        a.push(value(depth + 1));
        ws();
        if (p < t.size() && t[p] == ',') { p++; continue; }
        if (p < t.size() && t[p] == ']') { p++; return a; }
        fail("expected ',' or ']'");
      }
    }
    if (c == '"') return Json(str());
    if (lit("true")) return Json(true);
    if (lit("false")) return Json(false);
    if (lit("null")) return Json();
    if (c == '-' || (c >= '0' && c <= '9')) {
      size_t s = p;
      if (t[p] == '-') p++;
      while (p < t.size() && ((t[p] >= '0' && t[p] <= '9') || t[p] == '.' || t[p] == 'e' || t[p] == 'E' || t[p] == '+' || t[p] == '-')) p++;
      return Json::raw_number(t.substr(s, p - s));
    }
    fail("unexpected character");
  }
};
}  // namespace

Json Json::parse(const std::string& text) {
  Parser ps(text);
  Json v = ps.value(0);
  ps.ws();
  if (ps.p != text.size()) ps.fail("trailing characters");
  return v;
}

bool Json::as_bool() const {
  if (type_ == Type::Bool) return b_;
  if (type_ == Type::Number) return as_double() != 0;
  throw std::runtime_error("JSON value is not a bool");
}
int64_t Json::as_int() const {
  if (type_ == Type::Number) return (int64_t)std::stoll(s_.find_first_of(".eE") == std::string::npos ? s_ : std::to_string((int64_t)as_double()));
  if (type_ == Type::String) return std::stoll(s_);
  throw std::runtime_error("JSON value is not a number");
}
uint64_t Json::as_u64() const {
  if (type_ == Type::Number || type_ == Type::String) {
    if (s_.find_first_of(".eE") != std::string::npos) return (uint64_t)std::stod(s_);
    return std::stoull(s_);
  }
  throw std::runtime_error("JSON value is not a number");
}
double Json::as_double() const {
  if (type_ == Type::Number || type_ == Type::String) return std::stod(s_);
  throw std::runtime_error("JSON value is not a number");
}
const std::string& Json::as_string() const {
  if (type_ != Type::String) throw std::runtime_error("JSON value is not a string");
  return s_;
}
const std::string& Json::number_text() const {
  if (type_ != Type::Number) throw std::runtime_error("JSON value is not a number");
  return s_;
}
std::string Json::as_text() const {
  if (type_ == Type::String || type_ == Type::Number) return s_;
  if (type_ == Type::Bool) return b_ ? "true" : "false";
  if (type_ == Type::Null) return "";
  return dump();
}

size_t Json::size() const {
  if (type_ == Type::Array) return arr_.size();
  if (type_ == Type::Object) return obj_.size();
  return 0;
}
const Json& Json::operator[](size_t i) const {
  if (type_ != Type::Array || i >= arr_.size()) return kNull;
  return arr_[i];
}
const Json& Json::operator[](const std::string& k) const {
  if (type_ != Type::Object) return kNull;
  for (auto& kv : obj_)
    if (kv.first == k) return kv.second;
  return kNull;
}
bool Json::contains(const std::string& k) const {
  if (type_ != Type::Object) return false;
  for (auto& kv : obj_)
    if (kv.first == k) return true;
  return false;
}
Json& Json::push(const Json& v) {
  if (type_ == Type::Null) type_ = Type::Array;
  arr_.push_back(v);
  return *this;
}
Json& Json::set(const std::string& k, const Json& v) {
  if (type_ == Type::Null) type_ = Type::Object;
  for (auto& kv : obj_)
    if (kv.first == k) { kv.second = v; return *this; }
  obj_.emplace_back(k, v);
  return *this;
}

static void escape(std::string& out, const std::string& s) {
  out += '"';
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof b, "\\u%04x", c);
          out += b;
        } else out += char(c);
    }
  }
  out += '"';
}

void Json::dump_to(std::string& out) const {
  switch (type_) {
    case Type::Null: out += "null"; break;
    case Type::Bool: out += b_ ? "true" : "false"; break;
    case Type::Number: out += s_; break;
    case Type::String: escape(out, s_); break;
    case Type::Array:
      out += '[';
      for (size_t i = 0; i < arr_.size(); i++) {
        if (i) out += ',';
        arr_[i].dump_to(out);
      }
      out += ']';
      break;
    case Type::Object:
      out += '{';
      for (size_t i = 0; i < obj_.size(); i++) {
        if (i) out += ',';
        escape(out, obj_[i].first);
        out += ':';
        obj_[i].second.dump_to(out);
      }
      out += '}';
      break;
  }
}

std::string Json::dump() const {
  std::string o;
  dump_to(o);
  return o;
}

}  // namespace opal
