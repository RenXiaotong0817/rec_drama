// 模块：HTTP 服务
// 作用：最小 HTTP/1.1 服务器，暴露与 Java 版一致的端点。
#pragma once

#include <string>

#include "rec/json.hpp"
#include "rec/metrics.hpp"
#include "rec/service.hpp"
#include "rec/types.hpp"

namespace rec {

json::Value responseToJson(const Response& response);
Request requestFromJson(const json::Value& body);

int serveHttp(Recommender& recommender, InMemoryMetrics& metrics, const std::string& adminToken, int port);

}  // namespace rec
