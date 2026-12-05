#pragma once
#include <mutex>
#include <string>

#include "miner/algorithm.h"

namespace opal {

// Parses pool URLs:  scheme://host:port  or  scheme+unix:///path/to.sock
// Recognised transports: "+tcp" (default), "+ssl"/"+tls", "+unix".
PoolEndpoint parse_pool_url(const std::string& url);

// Blocking line-oriented socket (TCP, TLS or Unix domain).
class LineConnection {
 public:
  LineConnection();
  ~LineConnection();
  LineConnection(const LineConnection&) = delete;
  LineConnection& operator=(const LineConnection&) = delete;

  void connect(const PoolEndpoint& ep, int timeout_ms = 10000);
  void close();
  bool is_open() const { return fd_ >= 0; }
  void send_line(const std::string& line);  // appends '\n'; thread-safe
  // Returns true and sets `line` when a full line arrived within timeout.
  // Throws on disconnect/error.
  bool read_line(std::string& line, int timeout_ms);

 private:
  int fd_ = -1;
  void* ssl_ = nullptr;
  void* ssl_ctx_ = nullptr;
  std::string rbuf_;
  std::mutex send_mutex_;
  bool wait_readable(int timeout_ms);
  long raw_read(char* buf, size_t n);
};

}  // namespace opal
