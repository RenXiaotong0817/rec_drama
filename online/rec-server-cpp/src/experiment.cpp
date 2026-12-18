#include "rec/experiment.hpp"

#include <fstream>

#include "rec/artifact.hpp"
#include "rec/types.hpp"
#include "rec/yamlmini.hpp"

namespace rec {
namespace {

ExperimentBucket fallbackBucket(const std::string& layerName) {
    ExperimentBucket bucket;
    bucket.traffic = 1.0;
    if (layerName == "rank_fusion") bucket.weights = defaultRankWeights();
    if (layerName == "recall_quota") bucket.quotas = defaultRecallQuotas();
    return bucket;
}

ExperimentLayer fallbackConfigRank() {
    ExperimentLayer layer;
    layer.salt = "rank_fusion_v1";
    ExperimentBucket a;
    a.traffic = 0.5;
    a.weights = defaultRankWeights();
    ExperimentBucket b = a;
    b.params["use_decision_model"] = json::Value::of(true);
    layer.buckets["A"] = a;
    layer.buckets["B"] = b;
    layer.bucketOrder = {"A", "B"};
    return layer;
}

ExperimentLayer fallbackConfigRecall() {
    ExperimentLayer layer;
    layer.salt = "recall_quota_v1";
    ExperimentBucket a;
    a.traffic = 0.5;
    a.quotas = defaultRecallQuotas();
    ExperimentBucket b;
    b.traffic = 0.5;
    b.quotas = {{"popular", 24}, {"genre", 28}, {"vector", 38}, {"i2i", 22}, {"exploration", 18}, {"generative", 4}};
    layer.buckets["A"] = a;
    layer.buckets["B"] = b;
    layer.bucketOrder = {"A", "B"};
    return layer;
}

std::unordered_map<std::string, double> parseDoubleMap(const json::Value& node) {
    std::unordered_map<std::string, double> out;
    for (const auto& entry : node.entries()) {
        out[entry.first] = entry.second.asDouble();
    }
    return out;
}

std::unordered_map<std::string, int> parseIntMap(const json::Value& node) {
    std::unordered_map<std::string, int> out;
    for (const auto& entry : node.entries()) {
        out[entry.first] = entry.second.asInt();
    }
    return out;
}

}  // namespace

std::unordered_map<std::string, double> defaultRankWeights() {
    return {{"click", 0.25}, {"valid_play", 0.30}, {"finish", 0.25}, {"next_ep", 0.20}};
}

std::unordered_map<std::string, int> defaultRecallQuotas() {
    return {{"popular", 30}, {"genre", 30}, {"vector", 30}, {"i2i", 20}, {"exploration", 12}, {"generative", 4}};
}

bool ExperimentSelection::useDecisionModel() const {
    auto it = params.find("use_decision_model");
    if (it == params.end()) return false;
    return it->second.asBool(false);
}

ExperimentService::ExperimentService(std::string path) : path_(std::move(path)) {
    layers_["rank_fusion"] = fallbackConfigRank();
    layers_["recall_quota"] = fallbackConfigRecall();
}

void ExperimentService::reload() {
    std::ifstream probe(path_);
    if (!probe) {
        version_ = "local-default";
        layers_.clear();
        layers_["rank_fusion"] = fallbackConfigRank();
        layers_["recall_quota"] = fallbackConfigRecall();
        return;
    }
    json::Value root;
    try {
        root = yamlmini::parseFile(path_);
    } catch (...) {
        version_ = "local-default";
        layers_.clear();
        layers_["rank_fusion"] = fallbackConfigRank();
        layers_["recall_quota"] = fallbackConfigRecall();
        return;
    }
    version_ = root.get("version").asString("unknown");
    layers_.clear();
    for (const auto& layerEntry : root.get("layers").entries()) {
        ExperimentLayer layer;
        layer.salt = layerEntry.second.get("salt").asString("default");
        for (const auto& bucketEntry : layerEntry.second.get("buckets").entries()) {
            ExperimentBucket bucket;
            bucket.traffic = bucketEntry.second.get("traffic").asDouble();
            bucket.weights = parseDoubleMap(bucketEntry.second.get("weights"));
            bucket.quotas = parseIntMap(bucketEntry.second.get("quotas"));
            for (const auto& paramEntry : bucketEntry.second.get("params").entries()) {
                bucket.params[paramEntry.first] = paramEntry.second;
            }
            layer.buckets[bucketEntry.first] = bucket;
            layer.bucketOrder.push_back(bucketEntry.first);
        }
        layers_[layerEntry.first] = layer;
    }
    if (layers_.empty()) {
        layers_["rank_fusion"] = fallbackConfigRank();
        layers_["recall_quota"] = fallbackConfigRecall();
    }
}

ExperimentSelection ExperimentService::select(const std::string& userId) const {
    BucketHit rank = bucketOf(userId, "rank_fusion");
    BucketHit recall = bucketOf(userId, "recall_quota");
    ExperimentSelection selection;
    selection.expBucket = "rank_fusion=" + rank.name + ";recall_quota=" + recall.name;
    selection.layerBuckets.push_back({"rank_fusion", rank.name});
    selection.layerBuckets.push_back({"recall_quota", recall.name});
    selection.rankWeights = rank.bucket.weights.empty() ? defaultRankWeights() : rank.bucket.weights;
    selection.recallQuotas = recall.bucket.quotas.empty() ? defaultRecallQuotas() : recall.bucket.quotas;
    selection.params = rank.bucket.params;
    return selection;
}

ExperimentService::BucketHit ExperimentService::bucketOf(const std::string& userId, const std::string& layerName) const {
    auto it = layers_.find(layerName);
    if (it == layers_.end() || it->second.buckets.empty()) {
        return BucketHit{"A", fallbackBucket(layerName)};
    }
    const ExperimentLayer& layer = it->second;
    uint32_t bucket = util::javaFloorMod(static_cast<int32_t>(util::javaHash(userId + "|" + layer.salt)), 10000);
    double percentile = static_cast<double>(bucket) / 10000.0;
    double cumulative = 0.0;
    BucketHit last{"A", fallbackBucket(layerName)};
    for (const auto& name : layer.bucketOrder) {
        auto bucketIt = layer.buckets.find(name);
        if (bucketIt == layer.buckets.end()) continue;
        last = BucketHit{name, bucketIt->second};
        cumulative += bucketIt->second.traffic;
        if (percentile < cumulative) return last;
    }
    return last;
}

}  // namespace rec
