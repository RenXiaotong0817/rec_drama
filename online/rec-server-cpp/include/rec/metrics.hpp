// 模块：指标
// 作用：请求计数/降级/空结果/延迟直方图，输出 JSON 快照与 Prometheus 文本。
#pragma once

#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "rec/artifact.hpp"
#include "rec/json.hpp"

namespace rec {

class InMemoryMetrics : public VersionSink {
public:
    InMemoryMetrics();

    void record(long long latencyMs, bool degraded, bool empty, const std::string& channel,
                const std::string& bucket);
    void setArtifactVersions(const std::string& stable, const std::string& canary) override;

    json::Value snapshot();
    std::string prometheusText();

private:
    struct LabelState {
        long long requests = 0;
        long long degraded = 0;
        long long empty = 0;
        long long latencySum = 0;
        long long latencyCount = 0;
        std::vector<long long> histogram;
    };

    std::mutex mutex_;
    long long requests_ = 0;
    long long degraded_ = 0;
    long long empty_ = 0;
    long long latencySum_ = 0;
    std::unordered_map<std::string, LabelState> labels_;
    std::vector<long long> samples_;
    std::string stable_ = "none";
    std::string canary_;
    long long startedMs_ = 0;
};

}  // namespace rec
