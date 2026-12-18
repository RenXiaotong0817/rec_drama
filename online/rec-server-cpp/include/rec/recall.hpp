// 模块：多路召回
// 作用：vector/generative 索引 + popular/genre/i2i/exploration 通道 + 并行编排。
#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "rec/artifact.hpp"
#include "rec/types.hpp"

namespace rec {

struct ChannelResult {
    std::string channel;
    std::vector<ScoredDrama> items;
    long long latencyMs = 0;
};

struct RecallResult {
    std::vector<ChannelResult> channels;
    std::vector<std::string> degradeReasons;

    std::unordered_map<std::string, int> sizes() const;
    long long maxLatencyMs() const;
};

class IndexHolder {
public:
    IndexHolder(std::string root, const ArtifactRegistry& registry);
    void reload();
    bool ready() const { return ready_; }
    bool fallback() const { return fallback_; }
    std::string indexType() const { return indexType_; }
    std::string indexVersion() const { return indexVersion_; }
    std::string detail() const { return detail_; }
    int dimension() const { return dimension_; }

    bool userVector(const std::string& userId, const std::string& version, std::vector<double>& out) const;
    bool meanItemVectors(const std::vector<std::string>& dramaIds, const std::string& version, std::vector<double>& out) const;
    std::vector<ScoredDrama> search(const std::vector<double>& query, int topK, const std::string& version, const std::string& channel) const;

private:
    struct Slot {
        std::string indexType;
        std::string indexVersion;
        int dimension = 0;
        std::string vectorSource;
        std::vector<std::string> ids;
        std::vector<std::vector<double>> vectors;
        std::vector<std::vector<int>> graph;
        int efSearch = 32;
        std::unordered_map<std::string, std::vector<double>> itemVectors;
        std::unordered_map<std::string, std::vector<double>> userVectors;
        bool dropNonPositive() const { return vectorSource == "genre_onehot"; }
    };

    bool loadSlot(const std::string& version, Slot& out) const;
    const Slot* slotFor(const std::string& version) const;

    std::string root_;
    const ArtifactRegistry& registry_;
    bool ready_ = false;
    bool fallback_ = false;
    std::string indexType_ = "genre_space";
    std::string indexVersion_ = "none";
    std::string detail_ = "not_loaded";
    int dimension_ = 0;
    std::string activeVersion_;
    std::unordered_map<std::string, Slot> slots_;
};

class GenerativeClient {
public:
    GenerativeClient(std::string root, const ArtifactRegistry& registry);
    void reload();
    bool ready() const { return ready_; }
    std::string source() const { return source_; }
    std::string version() const { return version_; }
    std::string detail() const { return detail_; }
    int dramaCount() const { return dramaCount_; }

    std::vector<ScoredDrama> recall(const UserProfile& user, const FeatureSnapshot& snapshot,
                                    int limit, const std::string& version) const;

private:
    struct Slot {
        std::string source;
        std::string version;
        int dimension = 64;
        std::unordered_map<std::string, std::vector<double>> embeddings;
    };

    bool loadSlot(const std::string& version, Slot& out) const;
    const Slot* slotFor(const std::string& version) const;

    std::string root_;
    const ArtifactRegistry& registry_;
    bool ready_ = false;
    std::string source_ = "missing";
    std::string version_ = "none";
    std::string detail_ = "not_loaded";
    int dramaCount_ = 0;
    std::string activeVersion_;
    std::unordered_map<std::string, Slot> slots_;
};

class RecallOrchestrator {
public:
    RecallOrchestrator(const IndexHolder& holder, const GenerativeClient& generative,
                       int defaultQuota, int recallTimeoutMs);

    RecallResult recall(const UserProfile& user, const FeatureSnapshot& snapshot,
                        const std::unordered_map<std::string, int>& quotas,
                        const std::string& requestChannel, const std::string& version) const;
    RecallResult popularFallback(const UserProfile& user, const FeatureSnapshot& snapshot,
                                 int limit, const std::string& requestChannel) const;

private:
    const IndexHolder& holder_;
    const GenerativeClient& generative_;
    int defaultQuota_ = 30;
    int recallTimeoutMs_ = 40;
};

}  // namespace rec
