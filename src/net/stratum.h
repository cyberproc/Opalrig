#pragma once
// Reusable JSON-RPC-over-lines session. Covers classic stratum (BTC-like
// mining.subscribe/notify), XMRig-style login/job and plain JSON-RPC 2.0
// request/response (e.g. a local node gateway). Coin protocols subclass it
// and only implement the handshake, notifications and the submit encoding.
#include <atomic>
#include <functional>
#include <map>
#include <mutex>

#include "core/json.h"
#include "miner/algorithm.h"
#include "net/connection.h"

namespace opal {

class StratumSession : public Protocol {
 public:
  using ResponseHandler = std::function<void(const Json& result, const Json& error)>;

  StratumSession(const PoolEndpoint& ep, Callbacks cb, std::string tag = "pool");
  void run(std::atomic<bool>& stop) override;
  void close() override;

 protected:
  // Sends a request; `handler` runs on the session thread when the reply
  // arrives. Returns the request id.
  uint64_t call(const std::string& method, const Json& params, ResponseHandler handler = nullptr);
  void send_raw(const Json& msg);

  virtual void on_connected() = 0;
  virtual void on_notification(const std::string& method, const Json& params, const Json& msg) = 0;
  // Called about once a second (keepalives, polling).
  virtual void on_tick() {}
  // Requests with "id" sent by the server (rare: client.get_version, ...).
  virtual void on_server_request(const std::string& method, const Json& msg);

  // Accepted/rejected bookkeeping helper for submit replies.
  void report_result(const Share& s, const Json& result, const Json& error);

  PoolEndpoint ep_;
  Callbacks cb_;
  std::string tag_;
  bool jsonrpc2_ = false;  // add "jsonrpc":"2.0" to requests
  int idle_timeout_s_ = 180;

 private:
  LineConnection conn_;
  std::mutex mutex_;
  std::map<uint64_t, ResponseHandler> pending_;
  std::atomic<uint64_t> next_id_{1};
  double last_rx_ = 0;
};

// Shared utilities for difficulty/target conversions.
std::string error_text(const Json& error);

}  // namespace opal
