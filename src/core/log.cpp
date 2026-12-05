#include "core/log.h"

#include <cstdio>
#include <ctime>
#include <fstream>
#include <mutex>

namespace opal {

static LogLevel g_level = LogLevel::Info;
static bool g_color = true;
static std::mutex g_mutex;
static std::ofstream g_file;

void set_log_level(LogLevel l) { g_level = l; }
LogLevel log_level() { return g_level; }
void set_log_color(bool e) { g_color = e; }
void set_log_file(const std::string& path) {
  std::lock_guard<std::mutex> lk(g_mutex);
  g_file.open(path, std::ios::app);
}

void log_write(LogLevel l, const std::string& tag, const std::string& msg) {
  static const char* names[] = {"DBG", "INF", "INF", "WRN", "ERR"};
  static const char* colors[] = {"\x1b[90m", "", "\x1b[1;32m", "\x1b[1;33m", "\x1b[1;31m"};
  std::time_t t = std::time(nullptr);
  char ts[32];
  std::strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", std::localtime(&t));
  std::lock_guard<std::mutex> lk(g_mutex);
  int i = (int)l;
  if (g_color)
    std::fprintf(stdout, "[%s] %s%-7s %s\x1b[0m\n", ts, colors[i], tag.c_str(), msg.c_str());
  else
    std::fprintf(stdout, "[%s] %s %-7s %s\n", ts, names[i], tag.c_str(), msg.c_str());
  std::fflush(stdout);
  if (g_file.is_open()) g_file << "[" << ts << "] " << names[i] << " " << tag << " " << msg << std::endl;
}

}  // namespace opal
