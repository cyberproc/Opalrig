#pragma once
// Small JSON DOM. Numbers keep their original text so 256/512-bit integers
// sent by pools (Ergo "b", Pearl "target") survive without precision loss.
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace opal {

class Json {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };

  Json() = default;
  Json(std::nullptr_t) {}
  Json(bool b) : type_(Type::Bool), b_(b) {}
  Json(int v) : type_(Type::Number), s_(std::to_string(v)) {}
  Json(int64_t v) : type_(Type::Number), s_(std::to_string(v)) {}
  Json(uint64_t v) : type_(Type::Number), s_(std::to_string(v)) {}
  Json(double v);
  Json(const char* s) : type_(Type::String), s_(s) {}
  Json(const std::string& s) : type_(Type::String), s_(s) {}
  static Json array() { Json j; j.type_ = Type::Array; return j; }
  static Json object() { Json j; j.type_ = Type::Object; return j; }
  static Json raw_number(const std::string& text) { Json j; j.type_ = Type::Number; j.s_ = text; return j; }
  static Json array(std::initializer_list<Json> l) { Json j = array(); for (auto& v : l) j.push(v); return j; }

  static Json parse(const std::string& text);  // throws std::runtime_error

  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::Null; }
  bool is_bool() const { return type_ == Type::Bool; }
  bool is_number() const { return type_ == Type::Number; }
  bool is_string() const { return type_ == Type::String; }
  bool is_array() const { return type_ == Type::Array; }
  bool is_object() const { return type_ == Type::Object; }

  bool as_bool() const;
  int64_t as_int() const;
  uint64_t as_u64() const;
  double as_double() const;
  const std::string& as_string() const;  // string value
  const std::string& number_text() const;  // raw text of a number
  // String value, or the raw text of a number.
  std::string as_text() const;

  size_t size() const;
  const Json& operator[](size_t i) const;
  const Json& operator[](const std::string& key) const;  // Null if missing
  bool contains(const std::string& key) const;
  Json& push(const Json& v);
  Json& set(const std::string& key, const Json& v);
  const std::vector<Json>& items() const { return arr_; }
  const std::vector<std::pair<std::string, Json>>& members() const { return obj_; }

  std::string dump() const;

 private:
  Type type_ = Type::Null;
  bool b_ = false;
  std::string s_;
  std::vector<Json> arr_;
  std::vector<std::pair<std::string, Json>> obj_;
  void dump_to(std::string& out) const;
};

}  // namespace opal
