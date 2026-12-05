#include "net/connection.h"

#include <cerrno>
#include <cstring>
#include <stdexcept>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
typedef int socklen_t;
#define CLOSESOCK closesocket
#else
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#define CLOSESOCK ::close
#endif

#ifdef OPALRIG_TLS
#include <openssl/err.h>
#include <openssl/ssl.h>
#endif

#include "core/log.h"

namespace opal {

PoolEndpoint parse_pool_url(const std::string& url) {
  PoolEndpoint ep;
  ep.url = url;
  std::string rest = url;
  size_t p = rest.find("://");
  if (p == std::string::npos) {
    ep.scheme = "stratum";
  } else {
    std::string sch = rest.substr(0, p);
    rest = rest.substr(p + 3);
    size_t plus = sch.find('+');
    std::string transport = "tcp";
    if (plus != std::string::npos) {
      transport = sch.substr(plus + 1);
      sch = sch.substr(0, plus);
    }
    ep.scheme = sch;
    if (transport == "ssl" || transport == "tls") ep.tls = true;
    else if (transport == "unix") {
      ep.path = rest;
      if (ep.path.empty()) throw std::invalid_argument("missing unix socket path in " + url);
      return ep;
    } else if (transport != "tcp")
      throw std::invalid_argument("unknown transport '" + transport + "' in " + url);
  }
  if (ep.scheme == "stratum2" || ep.scheme == "stratum1") ep.scheme = "stratum";
  if (ep.scheme == "ssl") { ep.scheme = "stratum"; ep.tls = true; }
  size_t slash = rest.find('/');
  if (slash != std::string::npos) rest = rest.substr(0, slash);
  size_t colon = rest.rfind(':');
  if (colon == std::string::npos) throw std::invalid_argument("missing port in pool url: " + url);
  ep.host = rest.substr(0, colon);
  if (!ep.host.empty() && ep.host.front() == '[' && ep.host.back() == ']') ep.host = ep.host.substr(1, ep.host.size() - 2);
  ep.port = std::stoi(rest.substr(colon + 1));
  if (ep.host.empty() || ep.port <= 0 || ep.port > 65535) throw std::invalid_argument("bad host/port in pool url: " + url);
  return ep;
}

LineConnection::LineConnection() {
#ifdef _WIN32
  static bool init = [] { WSADATA w; return WSAStartup(MAKEWORD(2, 2), &w) == 0; }();
  (void)init;
#endif
}
LineConnection::~LineConnection() { close(); }

void LineConnection::close() {
#ifdef OPALRIG_TLS
  if (ssl_) { SSL_shutdown((SSL*)ssl_); SSL_free((SSL*)ssl_); ssl_ = nullptr; }
  if (ssl_ctx_) { SSL_CTX_free((SSL_CTX*)ssl_ctx_); ssl_ctx_ = nullptr; }
#endif
  if (fd_ >= 0) {
#ifndef _WIN32
    ::shutdown(fd_, SHUT_RDWR);
#endif
    CLOSESOCK(fd_);
  }
  fd_ = -1;
  rbuf_.clear();
}

void LineConnection::connect(const PoolEndpoint& ep, int timeout_ms) {
  close();
#ifndef _WIN32
  if (!ep.path.empty()) {
    int s = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0) throw std::runtime_error("socket(AF_UNIX) failed");
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    if (ep.path.size() >= sizeof a.sun_path) { CLOSESOCK(s); throw std::runtime_error("unix socket path too long"); }
    std::strcpy(a.sun_path, ep.path.c_str());
    if (::connect(s, (sockaddr*)&a, sizeof a) != 0) {
      int e = errno;
      CLOSESOCK(s);
      throw std::runtime_error("connect(" + ep.path + "): " + std::strerror(e));
    }
    fd_ = s;
    return;
  }
#endif
  addrinfo hints{}, *res = nullptr;
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  int rc = getaddrinfo(ep.host.c_str(), std::to_string(ep.port).c_str(), &hints, &res);
  if (rc != 0) throw std::runtime_error("cannot resolve " + ep.host + ": " + gai_strerror(rc));
  std::string last_err = "no addresses";
  for (addrinfo* ai = res; ai; ai = ai->ai_next) {
    int s = (int)::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (s < 0) continue;
#ifndef _WIN32
    int fl = fcntl(s, F_GETFL, 0);
    fcntl(s, F_SETFL, fl | O_NONBLOCK);
    int r = ::connect(s, ai->ai_addr, (socklen_t)ai->ai_addrlen);
    if (r != 0 && errno == EINPROGRESS) {
      pollfd pfd{s, POLLOUT, 0};
      if (poll(&pfd, 1, timeout_ms) == 1) {
        int err = 0;
        socklen_t len = sizeof err;
        getsockopt(s, SOL_SOCKET, SO_ERROR, &err, &len);
        r = err == 0 ? 0 : -1;
        if (err) errno = err;
      } else {
        errno = ETIMEDOUT;
      }
    }
    fcntl(s, F_SETFL, fl);
#else
    int r = ::connect(s, ai->ai_addr, (int)ai->ai_addrlen);
#endif
    if (r == 0) {
      fd_ = s;
      break;
    }
    last_err = std::strerror(errno);
    CLOSESOCK(s);
  }
  freeaddrinfo(res);
  if (fd_ < 0) throw std::runtime_error("connect " + ep.host + ":" + std::to_string(ep.port) + ": " + last_err);
  int one = 1;
  setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof one);
  setsockopt(fd_, SOL_SOCKET, SO_KEEPALIVE, (const char*)&one, sizeof one);

  if (ep.tls) {
#ifdef OPALRIG_TLS
    SSL_CTX* ctx = SSL_CTX_new(TLS_client_method());
    ssl_ctx_ = ctx;
    // Mining pools very commonly use self-signed certificates; like other
    // miners we encrypt but do not authenticate the pool certificate.
    SSL_CTX_set_verify(ctx, SSL_VERIFY_NONE, nullptr);
    SSL* ssl = SSL_new(ctx);
    ssl_ = ssl;
    SSL_set_fd(ssl, fd_);
    SSL_set_tlsext_host_name(ssl, ep.host.c_str());
    if (SSL_connect(ssl) != 1) {
      char buf[256];
      ERR_error_string_n(ERR_get_error(), buf, sizeof buf);
      close();
      throw std::runtime_error(std::string("TLS handshake failed: ") + buf);
    }
#else
    close();
    throw std::runtime_error("this build has no TLS support (rebuild with OpenSSL)");
#endif
  }
}

void LineConnection::send_line(const std::string& line) {
  std::lock_guard<std::mutex> lk(send_mutex_);
  if (fd_ < 0) throw std::runtime_error("not connected");
  std::string data = line + "\n";
  size_t off = 0;
  while (off < data.size()) {
    long n;
#ifdef OPALRIG_TLS
    if (ssl_) n = SSL_write((SSL*)ssl_, data.data() + off, (int)(data.size() - off));
    else
#endif
#ifdef _WIN32
      n = ::send(fd_, data.data() + off, (int)(data.size() - off), 0);
#else
      n = ::send(fd_, data.data() + off, data.size() - off, MSG_NOSIGNAL);
#endif
    if (n <= 0) throw std::runtime_error("send failed");
    off += (size_t)n;
  }
  LOGD("net", ">> ", line);
}

bool LineConnection::wait_readable(int timeout_ms) {
#ifdef OPALRIG_TLS
  if (ssl_ && SSL_pending((SSL*)ssl_) > 0) return true;
#endif
#ifdef _WIN32
  fd_set rf;
  FD_ZERO(&rf);
  FD_SET(fd_, &rf);
  timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
  return select(fd_ + 1, &rf, nullptr, nullptr, &tv) > 0;
#else
  pollfd pfd{fd_, POLLIN, 0};
  int r = poll(&pfd, 1, timeout_ms);
  return r > 0;
#endif
}

long LineConnection::raw_read(char* buf, size_t n) {
#ifdef OPALRIG_TLS
  if (ssl_) return SSL_read((SSL*)ssl_, buf, (int)n);
#endif
  return ::recv(fd_, buf, (int)n, 0);
}

bool LineConnection::read_line(std::string& line, int timeout_ms) {
  if (fd_ < 0) throw std::runtime_error("not connected");
  while (true) {
    size_t nl = rbuf_.find('\n');
    if (nl != std::string::npos) {
      line = rbuf_.substr(0, nl);
      rbuf_.erase(0, nl + 1);
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty()) continue;
      LOGD("net", "<< ", line);
      return true;
    }
    if (rbuf_.size() > (4u << 20)) throw std::runtime_error("line too long from server");
    if (!wait_readable(timeout_ms)) return false;
    char buf[16384];
    long n = raw_read(buf, sizeof buf);
    if (n <= 0) throw std::runtime_error("connection closed by remote");
    rbuf_.append(buf, (size_t)n);
  }
}

}  // namespace opal
