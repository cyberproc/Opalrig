#include "net/stratum.h"

#include "core/log.h"

namespace opal {

std::string error_text(const Json& e) {
  if (e.is_null()) return "";
  if (e.is_string()) return e.as_string();
  if (e.is_array() && e.size() >= 2) return e[1].as_text();
  if (e.is_object()) {
    if (e.contains("message")) return e["message"].as_text();
    return e.dump();
  }
  return e.dump();
}

StratumSession::StratumSession(const PoolEndpoint& ep, Callbacks cb, std::string tag)
    : ep_(ep), cb_(std::move(cb)), tag_(std::move(tag)) {}

void StratumSession::close() { conn_.close(); }

void StratumSession::send_raw(const Json& msg) { conn_.send_line(msg.dump()); }

uint64_t StratumSession::call(const std::string& method, const Json& params, ResponseHandler handler) {
  uint64_t id = next_id_++;
  Json req = Json::object();
  req.set("id", Json(id));
  if (jsonrpc2_) req.set("jsonrpc", "2.0");
  req.set("method", method);
  req.set("params", params);
  {
    std::lock_guard<std::mutex> lk(mutex_);
    pending_[id] = std::move(handler);
  }
  conn_.send_line(req.dump());
  return id;
}

void StratumSession::on_server_request(const std::string& method, const Json& msg) {
  Json reply = Json::object();
  reply.set("id", msg["id"]);
  if (method == "client.get_version") reply.set("result", std::string("OpalRig/") + OPALRIG_VERSION);
  else reply.set("result", Json());
  reply.set("error", Json());
  send_raw(reply);
}

void StratumSession::report_result(const Share& s, const Json& result, const Json& error) {
  bool ok = error.is_null() && !(result.is_bool() && !result.as_bool()) &&
            !(result.is_object() && result.contains("status") && result["status"].as_text() != "OK" &&
              result["status"].as_text() != "ok");
  std::string reason = ok ? "" : (error.is_null() ? result.dump() : error_text(error));
  if (cb_.on_result) cb_.on_result(s, ok, reason);
}

void StratumSession::run(std::atomic<bool>& stop) {
  if (ep_.path.empty()) LOGI(tag_, "connecting to ", ep_.host, ":", ep_.port, ep_.tls ? " (TLS)" : "");
  else LOGI(tag_, "connecting to ", ep_.path);
  conn_.connect(ep_);
  last_rx_ = now_seconds();
  on_connected();
  double last_tick = 0;
  std::string line;
  while (!stop) {
    if (conn_.read_line(line, 250)) {
      last_rx_ = now_seconds();
      Json msg;
      try {
        msg = Json::parse(line);
      } catch (const std::exception& e) {
        LOGW(tag_, "ignoring malformed message: ", e.what());
        continue;
      }
      const Json& method = msg["method"];
      if (method.is_string()) {
        if (!msg["id"].is_null() && msg["id"].as_text() != "" && !msg.contains("result") &&
            (method.as_string().rfind("client.", 0) == 0))
          on_server_request(method.as_string(), msg);
        else
          on_notification(method.as_string(), msg["params"], msg);
        continue;
      }
      if (msg.contains("id") && !msg["id"].is_null()) {
        uint64_t id = 0;
        try { id = msg["id"].as_u64(); } catch (...) { continue; }
        ResponseHandler h;
        {
          std::lock_guard<std::mutex> lk(mutex_);
          auto it = pending_.find(id);
          if (it == pending_.end()) continue;
          h = std::move(it->second);
          pending_.erase(it);
        }
        if (h) h(msg["result"], msg["error"]);
      }
    }
    double now = now_seconds();
    if (now - last_tick >= 1.0) {
      last_tick = now;
      on_tick();
    }
    if (idle_timeout_s_ > 0 && now - last_rx_ > idle_timeout_s_)
      throw std::runtime_error("no data from pool for " + std::to_string(idle_timeout_s_) + "s");
  }
}

}  // namespace opal
