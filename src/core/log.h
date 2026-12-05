#pragma once
#include <sstream>
#include <string>

namespace opal {

enum class LogLevel { Debug = 0, Info, Notice, Warn, Error };

void set_log_level(LogLevel l);
LogLevel log_level();
void set_log_color(bool enabled);
void set_log_file(const std::string& path);
void log_write(LogLevel l, const std::string& tag, const std::string& msg);

namespace detail {
inline void cat(std::ostringstream&) {}
template <typename T, typename... R> void cat(std::ostringstream& o, const T& v, const R&... r) {
  o << v;
  cat(o, r...);
}
}  // namespace detail

template <typename... A> void log(LogLevel l, const std::string& tag, const A&... a) {
  if (l < log_level()) return;
  std::ostringstream o;
  detail::cat(o, a...);
  log_write(l, tag, o.str());
}

#define LOGD(tag, ...) ::opal::log(::opal::LogLevel::Debug, tag, __VA_ARGS__)
#define LOGI(tag, ...) ::opal::log(::opal::LogLevel::Info, tag, __VA_ARGS__)
#define LOGN(tag, ...) ::opal::log(::opal::LogLevel::Notice, tag, __VA_ARGS__)
#define LOGW(tag, ...) ::opal::log(::opal::LogLevel::Warn, tag, __VA_ARGS__)
#define LOGE(tag, ...) ::opal::log(::opal::LogLevel::Error, tag, __VA_ARGS__)

}  // namespace opal
