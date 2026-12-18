// 模块：实验分桶
// 作用：与 Java ExperimentService 对齐：复刻 String.hashCode 分桶、下发权重/配额。
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "rec/json.hpp"
#include "rec/types.hpp"

namespace rec {

struct ExperimentBucket {
    double traffic = 0.0;
    std::unordered_map<std::string, double> weights;
    std::unordered_map<std::string, int> quotas;
    std::unordered_map<std::string, json::Value> params;
};

struct ExperimentLayer {
    std::string salt;
    std::vector<std::string> bucketOrder;
    std::unordered_map<std::string, ExperimentBucket> buckets;
};

struct ExperimentSelection {
    std::string expBucket;
    std::vector<std::pair<std::string, std::string>> layerBuckets;
    std::unordered_map<std::string, double> rankWeights;
    std::unordered_map<std::string, int> recallQuotas;
    std::unordered_map<std::string, json::Value> params;

    bool useDecisionModel() const;
};

std::unordered_map<std::string, double> defaultRankWeights();
std::unordered_map<std::string, int> defaultRecallQuotas();

class ExperimentService {
public:
    explicit ExperimentService(std::string path);
    void reload();
    ExperimentSelection select(const std::string& userId) const;
    std::string version() const { return version_; }
    int layerCount() const { return static_cast<int>(layers_.size()); }

private:
    struct BucketHit {
        std::string name;
        ExperimentBucket bucket;
    };
    BucketHit bucketOf(const std::string& userId, const std::string& layerName) const;

    std::string path_;
    std::string version_ = "local-default";
    std::unordered_map<std::string, ExperimentLayer> layers_;
};

}  // namespace rec
