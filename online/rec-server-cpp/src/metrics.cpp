#include "rec/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

#include "rec/types.hpp"

namespace rec {
namespace {

const std::vector<double> kLatencyBoundsMs = {5, 10, 25, 50, 100, 250, 500};
const size_t kMaxSamples = 2000;

std::string sanitize(const std::string& value) {
    std::string trimmed = util::trim(value);
    if (trimmed.empty()) return "unknown";
    std::string out;
    out.reserve(trimmed.size());
    for (unsigned char c : trimmed) {
        bool keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                    c == '_' || c == '.' || c == '=' || c == ';' || c == '-';
        out += keep ? static_cast<char>(c) : '_';
    }
    return out;
}

std::pair<std::string, std::string> splitKey(const std::string& key) {
    size_t pos = key.find('|');
    if (pos == std::string::npos) return {key, "unknown"};
    return {key.substr(0, pos), key.substr(pos + 1)};
}

int bucketIndex(long long latencyMs) {
    for (size_t i = 0; i < kLatencyBoundsMs.size(); ++i) {
        if (static_cast<double>(latencyMs) <= kLatencyBoundsMs[i]) return static_cast<int>(i);
    }
    return static_cast<int>(kLatencyBoundsMs.size());
}

double round4(double value) { return std::round(value * 10000.0) / 10000.0; }

std::string numberText(double value) {
    if (value == static_cast<long long>(value)) return std::to_string(static_cast<long long>(value));
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%g", value);
    return std::string(buffer);
}

std::string escapeLabel(const std::string& value) {
    std::string out;
    for (char c : value) {
        if (c == '\\' || c == '"') out += '\\';
        out += c;
    }
    return out;
}

}  // namespace

InMemoryMetrics::InMemoryMetrics() : startedMs_(util::nowMillis()) {}

void InMemoryMetrics::record(long long latencyMs, bool degraded, bool empty, const std::string& channel,
                             const std::string& bucket) {
    std::lock_guard<std::mutex> guard(mutex_);
    ++requests_;
    latencySum_ += latencyMs;
    std::string key = sanitize(channel) + "|" + sanitize(bucket);
    LabelState& state = labels_[key];
    if (state.histogram.empty()) state.histogram.assign(kLatencyBoundsMs.size() + 1, 0);
    ++state.requests;
    state.latencySum += latencyMs;
    ++state.latencyCount;
    ++state.histogram[bucketIndex(latencyMs)];
    if (degraded) {
        ++degraded_;
        ++state.degraded;
    }
    if (empty) {
        ++empty_;
        ++state.empty;
    }
    samples_.push_back(latencyMs);
    if (samples_.size() > kMaxSamples) {
        samples_.erase(samples_.begin(), samples_.begin() + static_cast<long>(samples_.size() - kMaxSamples));
    }
}

void InMemoryMetrics::setArtifactVersions(const std::string& stable, const std::string& canary) {
    std::lock_guard<std::mutex> guard(mutex_);
    stable_ = stable.empty() ? "none" : stable;
    canary_ = canary;
}

json::Value InMemoryMetrics::snapshot() {
    std::lock_guard<std::mutex> guard(mutex_);
    json::Value body = json::Value::objectValue();
    double average = requests_ > 0 ? static_cast<double>(latencySum_) / static_cast<double>(requests_) : 0.0;
    body.set("requests", json::Value::of(static_cast<double>(requests_)));
    body.set("degraded", json::Value::of(static_cast<double>(degraded_)));
    body.set("empty", json::Value::of(static_cast<double>(empty_)));
    body.set("degrade_rate", json::Value::of(requests_ > 0 ? round4(static_cast<double>(degraded_) / requests_) : 0.0));
    body.set("empty_rate", json::Value::of(requests_ > 0 ? round4(static_cast<double>(empty_) / requests_) : 0.0));
    body.set("avg_latency_ms", json::Value::of(round4(average)));
    long long p99 = 0;
    if (!samples_.empty()) {
        std::vector<long long> sorted = samples_;
        std::sort(sorted.begin(), sorted.end());
        size_t index = static_cast<size_t>(std::ceil(0.99 * static_cast<double>(sorted.size())));
        if (index == 0) index = 1;
        if (index > sorted.size()) index = sorted.size();
        p99 = sorted[index - 1];
    }
    body.set("p99_latency_ms", json::Value::of(static_cast<double>(p99)));
    body.set("uptime_ms", json::Value::of(static_cast<double>(util::nowMillis() - startedMs_)));
    body.set("stable_version", json::Value::of(stable_));
    if (!canary_.empty()) body.set("canary_version", json::Value::of(canary_));
    return body;
}

std::string InMemoryMetrics::prometheusText() {
    std::lock_guard<std::mutex> guard(mutex_);
    std::ostringstream out;
    out << "# HELP rec_requests_total Total recommendation requests.\n# TYPE rec_requests_total counter\n";
    for (const auto& entry : labels_) {
        auto labels = splitKey(entry.first);
        out << "rec_requests_total{channel=\"" << labels.first << "\",bucket=\"" << labels.second
            << "\"} " << entry.second.requests << "\n";
    }
    out << "# HELP rec_degraded_total Degraded recommendation responses.\n# TYPE rec_degraded_total counter\n";
    for (const auto& entry : labels_) {
        auto labels = splitKey(entry.first);
        out << "rec_degraded_total{channel=\"" << labels.first << "\",bucket=\"" << labels.second
            << "\"} " << entry.second.degraded << "\n";
    }
    out << "# HELP rec_empty_total Empty recommendation responses.\n# TYPE rec_empty_total counter\n";
    for (const auto& entry : labels_) {
        auto labels = splitKey(entry.first);
        out << "rec_empty_total{channel=\"" << labels.first << "\",bucket=\"" << labels.second
            << "\"} " << entry.second.empty << "\n";
    }
    out << "# HELP rec_latency_ms Recommendation latency in milliseconds.\n# TYPE rec_latency_ms histogram\n";
    for (const auto& entry : labels_) {
        auto labels = splitKey(entry.first);
        long long cumulative = 0;
        for (size_t i = 0; i < kLatencyBoundsMs.size(); ++i) {
            cumulative += entry.second.histogram[i];
            out << "rec_latency_ms_bucket{le=\"" << numberText(kLatencyBoundsMs[i]) << "\",channel=\""
                << labels.first << "\",bucket=\"" << labels.second << "\"} " << cumulative << "\n";
        }
        cumulative += entry.second.histogram[kLatencyBoundsMs.size()];
        out << "rec_latency_ms_bucket{le=\"+Inf\",channel=\"" << labels.first << "\",bucket=\""
            << labels.second << "\"} " << cumulative << "\n";
        out << "rec_latency_ms_sum{channel=\"" << labels.first << "\",bucket=\"" << labels.second
            << "\"} " << entry.second.latencySum << "\n";
        out << "rec_latency_ms_count{channel=\"" << labels.first << "\",bucket=\"" << labels.second
            << "\"} " << entry.second.latencyCount << "\n";
    }
    out << "# HELP rec_artifact_info Currently loaded artifact versions.\n# TYPE rec_artifact_info gauge\n";
    out << "rec_artifact_info{version=\"" << escapeLabel(stable_) << "\",role=\"stable\"} 1\n";
    if (!canary_.empty()) {
        out << "rec_artifact_info{version=\"" << escapeLabel(canary_) << "\",role=\"canary\"} 1\n";
    }
    return out.str();
}

}  // namespace rec
