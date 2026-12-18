// 模块：在线特征
// 作用：本地 CSV 快照 + artifact feature_store + 小容量缓存。
#pragma once

#include <list>
#include <string>
#include <unordered_map>

#include "rec/artifact.hpp"
#include "rec/types.hpp"

namespace rec {

struct DramaStat {
    int onlineDays = 0;
    double ctr = 0.0;
    double finishRate = 0.0;
};

class FeatureCache {
public:
    explicit FeatureCache(size_t capacity = 1024);
    void put(const std::string& key, const json::Value& value);
    bool get(const std::string& key, json::Value& out);
    void clear();
    size_t size();

private:
    size_t capacity_;
    std::list<std::pair<std::string, json::Value>> order_;
    std::unordered_map<std::string, std::list<std::pair<std::string, json::Value>>::iterator> index_;
};

class LocalFeatureStore {
public:
    explicit LocalFeatureStore(std::string dataDir);
    void reload();
    const FeatureSnapshot& snapshot() const { return snapshot_; }

private:
    std::string dataDir_;
    FeatureSnapshot snapshot_;
};

class ArtifactFeatureStore {
public:
    ArtifactFeatureStore(std::string root, FeatureCache& cache, const ArtifactRegistry& registry);
    void reload();

    bool ready() const { return ready_; }
    bool fallback() const { return fallback_; }
    std::string source() const { return source_; }
    std::string featureVersion() const { return featureVersion_; }
    std::string asOf() const { return asOf_; }
    std::string detail() const { return detail_; }

    bool dramaStat(const std::string& dramaId, const std::string& version, DramaStat& out);
    bool recentFinish(const std::string& userId, const std::string& version, int& out);

private:
    struct Slot {
        std::string featureVersion;
        std::string asOf;
        std::unordered_map<std::string, DramaStat> dramas;
        std::unordered_map<std::string, int> users;
    };

    bool loadSlot(const std::string& version, Slot& out);
    const Slot* slotFor(const std::string& version) const;

    std::string root_;
    FeatureCache& cache_;
    const ArtifactRegistry& registry_;
    bool ready_ = false;
    bool fallback_ = false;
    std::string source_ = "missing";
    std::string detail_ = "not_loaded";
    std::string featureVersion_ = "none";
    std::string asOf_;
    std::string activeVersion_;
    std::unordered_map<std::string, Slot> slots_;
};

}  // namespace rec
