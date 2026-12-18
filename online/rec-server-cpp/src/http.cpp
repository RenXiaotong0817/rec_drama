#include "rec/http.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <map>
#include <sstream>
#include <thread>
#include <vector>

namespace rec {
namespace {

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers;
    std::string body;
};

std::string toLower(const std::string& value) {
    std::string out = value;
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return std::tolower(c); });
    return out;
}

std::string reasonPhrase(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        default: return "Internal Server Error";
    }
}

bool readRequest(int fd, HttpRequest& out) {
    std::string buffer;
    char chunk[4096];
    size_t headerEnd = std::string::npos;
    while (headerEnd == std::string::npos) {
        ssize_t read = recv(fd, chunk, sizeof(chunk), 0);
        if (read <= 0) return false;
        buffer.append(chunk, static_cast<size_t>(read));
        headerEnd = buffer.find("\r\n\r\n");
        if (buffer.size() > 1024 * 1024) return false;
    }
    std::string head = buffer.substr(0, headerEnd);
    std::istringstream stream(head);
    std::string requestLine;
    std::getline(stream, requestLine);
    if (!requestLine.empty() && requestLine.back() == '\r') requestLine.pop_back();
    std::istringstream line(requestLine);
    std::string version;
    line >> out.method >> out.path >> version;
    std::string headerLine;
    while (std::getline(stream, headerLine)) {
        if (!headerLine.empty() && headerLine.back() == '\r') headerLine.pop_back();
        size_t colon = headerLine.find(':');
        if (colon == std::string::npos) continue;
        std::string name = toLower(headerLine.substr(0, colon));
        std::string value = headerLine.substr(colon + 1);
        out.headers[name] = std::string(value.begin() + std::min<size_t>(value.find_first_not_of(" "), value.size()),
                                        value.end());
    }
    size_t contentLength = 0;
    auto lengthIt = out.headers.find("content-length");
    if (lengthIt != out.headers.end()) {
        try {
            contentLength = static_cast<size_t>(std::stoul(lengthIt->second));
        } catch (...) {
            contentLength = 0;
        }
    }
    out.body = buffer.substr(headerEnd + 4);
    while (out.body.size() < contentLength) {
        ssize_t read = recv(fd, chunk, sizeof(chunk), 0);
        if (read <= 0) break;
        out.body.append(chunk, static_cast<size_t>(read));
    }
    return true;
}

void writeResponse(int fd, int status, const std::string& contentType, const std::string& body) {
    std::ostringstream head;
    head << "HTTP/1.1 " << status << " " << reasonPhrase(status) << "\r\n";
    head << "Content-Type: " << contentType << "\r\n";
    head << "Content-Length: " << body.size() << "\r\n";
    head << "Connection: close\r\n\r\n";
    std::string payload = head.str() + body;
    send(fd, payload.c_str(), payload.size(), 0);
}

void writeJson(int fd, int status, const json::Value& body) {
    writeResponse(fd, status, "application/json;charset=UTF-8", body.serialize());
}

json::Value errorBody(const std::string& code, const std::string& message) {
    json::Value body = json::Value::objectValue();
    body.set("error", json::Value::of(code));
    body.set("message", json::Value::of(message));
    body.set("ts", json::Value::of(util::nowIso()));
    return body;
}

void handleClient(int fd, Recommender& recommender, InMemoryMetrics& metrics, const std::string& adminToken) {
    HttpRequest request;
    if (!readRequest(fd, request)) {
        close(fd);
        return;
    }
    try {
        if (request.path == "/health") {
            writeJson(fd, 200, recommender.health());
        } else if (request.path == "/api/v1/version") {
            writeJson(fd, 200, recommender.versionInfo());
        } else if (request.path == "/api/v1/metrics") {
            writeJson(fd, 200, metrics.snapshot());
        } else if (request.path == "/metrics") {
            writeResponse(fd, 200, "text/plain; version=0.0.4; charset=utf-8", metrics.prometheusText());
        } else if (request.path == "/api/v1/recommend") {
            if (request.method != "POST") {
                writeJson(fd, 405, errorBody("method_not_allowed", "POST required"));
            } else {
                try {
                    Request parsed = requestFromJson(json::parse(request.body));
                    writeJson(fd, 200, responseToJson(recommender.recommend(parsed)));
                } catch (const std::invalid_argument& exception) {
                    writeJson(fd, 400, errorBody("bad_request", exception.what()));
                } catch (const std::exception& exception) {
                    writeJson(fd, 400, errorBody("bad_request", exception.what()));
                }
            }
        } else if (request.path == "/admin/reload") {
            if (request.method != "POST") {
                writeJson(fd, 405, errorBody("method_not_allowed", "POST required"));
            } else if (request.headers["x-admin-token"] != adminToken) {
                writeJson(fd, 401, errorBody("unauthorized", "invalid admin token"));
            } else {
                recommender.reload();
                writeJson(fd, 200, recommender.reloadInfo());
            }
        } else {
            writeJson(fd, 404, errorBody("not_found", "unknown path"));
        }
    } catch (const std::exception& exception) {
        writeJson(fd, 500, errorBody("internal_error", exception.what()));
    }
    shutdown(fd, SHUT_RDWR);
    close(fd);
}

}  // namespace

Request requestFromJson(const json::Value& body) {
    Request request;
    request.userId = body.get("user_id").asString();
    request.channel = body.get("channel").asString();
    request.device = body.get("device").asString();
    if (body.has("limit") && body.get("limit").isNumber()) {
        request.limit = body.get("limit").asInt();
        request.hasLimit = true;
    }
    request.cursor = body.get("cursor").asString();
    request.debug = body.get("debug").asBool(false);
    return request;
}

json::Value responseToJson(const Response& response) {
    json::Value body = json::Value::objectValue();
    body.set("trace_id", json::Value::of(response.traceId));
    body.set("exp_bucket", json::Value::of(response.expBucket));
    json::Value buckets = json::Value::objectValue();
    for (const auto& entry : response.expBuckets) buckets.set(entry.first, json::Value::of(entry.second));
    body.set("exp_buckets", buckets);
    body.set("model_version", json::Value::of(response.modelVersion));
    body.set("artifact_role", json::Value::of(response.artifactRole));
    json::Value items = json::Value::arrayValue();
    for (const auto& item : response.items) {
        json::Value node = json::Value::objectValue();
        node.set("drama_id", json::Value::of(item.dramaId));
        node.set("drama_title", json::Value::of(item.dramaTitle));
        node.set("genre", json::Value::of(item.genre));
        node.set("episode_id", json::Value::of(item.episodeId));
        node.set("episode_no", json::Value::of(item.episodeNo));
        node.set("score", json::Value::of(item.score));
        json::Value tags = json::Value::arrayValue();
        for (const auto& tag : item.recallTags) tags.push(json::Value::of(tag));
        node.set("recall_tags", tags);
        json::Value scores = json::Value::objectValue();
        for (const auto& entry : item.rankScores) scores.set(entry.first, json::Value::of(entry.second));
        node.set("rank_scores", scores);
        items.push(node);
    }
    body.set("items", items);
    body.set("degrade_flag", json::Value::of(response.degradeFlag));
    json::Value reasons = json::Value::arrayValue();
    for (const auto& reason : response.degradeReasons) reasons.push(json::Value::of(reason));
    body.set("degrade_reasons", reasons);
    if (response.hasDebug) {
        json::Value debug = json::Value::objectValue();
        debug.set("latency_ms", json::Value::of(static_cast<double>(response.debug.latencyMs)));
        json::Value sizes = json::Value::objectValue();
        for (const auto& entry : response.debug.recallSizes) sizes.set(entry.first, json::Value::of(entry.second));
        debug.set("recall_sizes", sizes);
        debug.set("recall_max_latency_ms", json::Value::of(static_cast<double>(response.debug.recallMaxLatencyMs)));
        debug.set("prerank_ms", json::Value::of(static_cast<double>(response.debug.prerankMs)));
        debug.set("rank_ms", json::Value::of(static_cast<double>(response.debug.rankMs)));
        debug.set("rerank_ms", json::Value::of(static_cast<double>(response.debug.rerankMs)));
        json::Value weights = json::Value::objectValue();
        for (const auto& entry : response.debug.rankWeights) weights.set(entry.first, json::Value::of(entry.second));
        debug.set("rank_weights", weights);
        debug.set("experiment_version", json::Value::of(response.debug.experimentVersion));
        debug.set("total_timeout_ms", json::Value::of(response.debug.totalTimeoutMs));
        body.set("debug", debug);
    }
    return body;
}

int serveHttp(Recommender& recommender, InMemoryMetrics& metrics, const std::string& adminToken, int port) {
    int serverFd = socket(AF_INET, SOCK_STREAM, 0);
    if (serverFd < 0) {
        std::cerr << "failed to create socket" << std::endl;
        return 1;
    }
    int reuse = 1;
    setsockopt(serverFd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = INADDR_ANY;
    address.sin_port = htons(static_cast<uint16_t>(port));
    if (bind(serverFd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
        std::cerr << "failed to bind port " << port << std::endl;
        close(serverFd);
        return 1;
    }
    if (listen(serverFd, 64) < 0) {
        std::cerr << "failed to listen" << std::endl;
        close(serverFd);
        return 1;
    }
    std::cout << "rec-server-cpp listening on :" << port << std::endl;

    while (true) {
        sockaddr_in clientAddress{};
        socklen_t clientLength = sizeof(clientAddress);
        int clientFd = accept(serverFd, reinterpret_cast<sockaddr*>(&clientAddress), &clientLength);
        if (clientFd < 0) continue;
        std::thread(handleClient, clientFd, std::ref(recommender), std::ref(metrics), std::cref(adminToken)).detach();
    }
    close(serverFd);
    return 0;
}

}  // namespace rec
