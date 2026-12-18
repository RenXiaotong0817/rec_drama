#include "rec/rank.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

namespace rec {
namespace {

const std::vector<std::string> kDefaultTasks = {"click", "valid_play", "finish", "next_ep"};

std::string readFile(const std::string& path) {
    std::ifstream file(path);
    if (!file) return {};
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

double sigmoid(double value) { return 1.0 / (1.0 + std::exp(-value)); }

double clamp01(double value) { return std::max(0.0, std::min(1.0, value)); }

double round4(double value) { return std::round(value * 10000.0) / 10000.0; }

std::string bucketOf(double value) {
    if (value <= 0) return "0";
    int bucket = static_cast<int>(std::log1p(value));
    if (bucket > 10) bucket = 10;
    return std::to_string(bucket);
}

std::string durationBucket(long long durationMs) {
    if (durationMs < 70000) return "1";
    if (durationMs < 110000) return "2";
    if (durationMs < 150000) return "3";
    return "4";
}

double stableNoise(const std::string& userId, const std::string& dramaId) {
    uint32_t hash = util::javaFloorMod(static_cast<int32_t>(util::javaHash(userId + "|" + dramaId)), 1000);
    return static_cast<double>(hash) / 100000.0;
}

std::unordered_map<std::string, double> defaultWeights() {
    return {{"click", 0.25}, {"valid_play", 0.30}, {"finish", 0.25}, {"next_ep", 0.20}};
}

}  // namespace

OnlineRankModel::OnlineRankModel(std::string root, const ArtifactRegistry& registry, ArtifactFeatureStore& store)
    : root_(std::move(root)), registry_(registry), store_(store) {}

void OnlineRankModel::reload() {
    std::string stable = registry_.version();
    slots_.clear();
    Slot stableSlot;
    if (!loadSlot(stable, stableSlot)) {
        ready_ = false;
        fallback_ = false;
        source_ = "p0_rules";
        detail_ = "rank_model.json unavailable for " + stable;
        return;
    }
    slots_[stable] = stableSlot;
    activeVersion_ = stable;
    if (!registry_.canaryVersion().empty() && registry_.canaryVersion() != stable) {
        Slot canarySlot;
        if (loadSlot(registry_.canaryVersion(), canarySlot)) slots_[registry_.canaryVersion()] = canarySlot;
    }
    ready_ = true;
    fallback_ = false;
    source_ = "hashed_linear_model";
    modelVersion_ = stableSlot.modelVersion;
    featureVersion_ = stableSlot.featureVersion;
    dimension_ = stableSlot.dimension;
    detail_ = "loaded rank_model versions=" + std::to_string(slots_.size());
}

bool OnlineRankModel::predict(const UserProfile& user, const Candidate& candidate, const FeatureSnapshot& snapshot,
                              const std::string& channel, const std::string& version, int pos,
                              std::unordered_map<std::string, double>& out) {
    const Slot* slot = slotFor(version);
    if (slot == nullptr) return false;
    std::vector<std::string> names = featureNames(user, candidate, snapshot, channel, version, *slot, pos);
    std::vector<double> scores(slot->tasks.size(), 0.0);
    for (const auto& name : names) {
        int index = static_cast<int>(util::fnv1a(name) % static_cast<uint64_t>(slot->dimension));
        for (size_t t = 0; t < slot->tasks.size(); ++t) {
            auto weightsIt = slot->weights.find(slot->tasks[t]);
            if (weightsIt == slot->weights.end()) continue;
            auto valueIt = weightsIt->second.find(index);
            if (valueIt != weightsIt->second.end()) scores[t] += valueIt->second;
        }
    }
    out.clear();
    for (size_t t = 0; t < slot->tasks.size(); ++t) {
        out[slot->tasks[t]] = sigmoid(scores[t]);
    }
    return true;
}

bool OnlineRankModel::loadSlot(const std::string& version, Slot& out) const {
    if (version.empty() || version == "mock-0.1.0") return false;
    std::string raw = readFile(root_ + "/" + version + "/rank_model.json");
    if (raw.empty()) return false;
    json::Value node;
    try {
        node = json::parse(raw);
    } catch (...) {
        return false;
    }
    out.dimension = node.get("dimension").asInt();
    if (out.dimension <= 0) return false;
    out.modelVersion = node.get("model_version").asString("unknown");
    out.featureVersion = node.get("feature_version").asString("unknown");
    for (const auto& task : node.get("tasks").items()) {
        std::string name = task.asString();
        if (!name.empty()) out.tasks.push_back(name);
    }
    if (out.tasks.empty()) out.tasks = kDefaultTasks;
    const json::Value& weightNode = node.get("weights");
    for (const auto& task : out.tasks) {
        std::unordered_map<int, double> taskWeights;
        for (const auto& entry : weightNode.get(task).entries()) {
            int index = 0;
            try {
                index = std::stoi(entry.first);
            } catch (...) {
                continue;
            }
            double value = entry.second.asDouble();
            if (value != 0.0) taskWeights[index] = value;
        }
        out.weights[task] = taskWeights;
    }
    for (const auto& entry : node.get("stats").get("drama").entries()) {
        DramaStat stat;
        stat.onlineDays = entry.second.get("online_days").asInt();
        stat.ctr = entry.second.get("ctr").asDouble();
        stat.finishRate = entry.second.get("finish_rate").asDouble();
        out.dramaStats[entry.first] = stat;
    }
    for (const auto& entry : node.get("stats").get("user").entries()) {
        out.recentFinish[entry.first] = entry.second.get("recent_finish_cnt").asInt();
    }
    return true;
}

const OnlineRankModel::Slot* OnlineRankModel::slotFor(const std::string& version) const {
    auto it = slots_.find(version);
    if (it != slots_.end()) return &it->second;
    it = slots_.find(activeVersion_);
    return it == slots_.end() ? nullptr : &it->second;
}

std::vector<std::string> OnlineRankModel::featureNames(const UserProfile& user, const Candidate& candidate,
                                                       const FeatureSnapshot& snapshot, const std::string& channel,
                                                       const std::string& version, const Slot& slot, int pos) {
    std::vector<std::string> features;
    features.reserve(24);
    features.push_back("bias");
    features.push_back("channel=" + channel);
    features.push_back("pos=" + bucketOf(static_cast<double>(pos)));
    features.push_back("duration=" + durationBucket(candidate.episode.durationMs));
    features.push_back("same_next=0");
    features.push_back("cold=0");
    features.push_back("progress=0");
    for (size_t i = 0; i < std::min<size_t>(3, user.declaredGenres.size()); ++i) {
        features.push_back("u_genre=" + user.declaredGenres[i]);
    }
    for (size_t i = 0; i < std::min<size_t>(2, user.newsInterestTags.size()); ++i) {
        features.push_back("u_tag=" + user.newsInterestTags[i]);
    }
    features.push_back("u_active7=" + bucketOf(static_cast<double>(user.activeDays7)));
    features.push_back("u_follow=" + bucketOf(user.followRate * 100.0));
    int recentFinish = 0;
    if (!store_.recentFinish(user.id, version, recentFinish)) {
        auto it = slot.recentFinish.find(user.id);
        recentFinish = it == slot.recentFinish.end() ? 0 : it->second;
    }
    features.push_back("u_recent_finish=" + bucketOf(static_cast<double>(recentFinish)));
    features.push_back("d_genre=" + candidate.drama.genre);
    features.push_back("d_status=" + candidate.drama.seriesStatus);
    features.push_back(std::string("d_new=") + (candidate.drama.isNew ? "1" : "0"));
    features.push_back("d_heat=" + bucketOf(candidate.drama.heatPrior * 100.0));
    DramaStat stat;
    if (!store_.dramaStat(candidate.drama.id, version, stat)) {
        auto it = slot.dramaStats.find(candidate.drama.id);
        if (it != slot.dramaStats.end()) stat = it->second;
    }
    features.push_back("d_ctr=" + bucketOf(stat.ctr * 100.0));
    features.push_back("d_finish=" + bucketOf(stat.finishRate * 100.0));
    features.push_back("d_online=" + bucketOf(static_cast<double>(stat.onlineDays)));
    features.push_back("s_session=" + bucketOf(static_cast<double>(user.sessionDramaIds.size())));
    features.push_back("s_long=" + bucketOf(static_cast<double>(user.longTermDramaIds.size())));
    features.push_back("s_progress=" + bucketOf(static_cast<double>(snapshot.progressSize(user.id))));
    if (!user.sessionDramaIds.empty()) {
        features.push_back("s_last=" + user.sessionDramaIds.back());
    }
    return features;
}

DecisionFusion::DecisionFusion(std::string root, const ArtifactRegistry& registry)
    : root_(std::move(root)), registry_(registry) {}

void DecisionFusion::reload() {
    std::string stable = registry_.version();
    slots_.clear();
    Slot stableSlot;
    if (!loadSlot(stable, stableSlot)) {
        ready_ = false;
        fallback_ = false;
        source_ = "exp_rank_fusion";
        detail_ = "decision_model.json unavailable for " + stable;
        return;
    }
    slots_[stable] = stableSlot;
    activeVersion_ = stable;
    if (!registry_.canaryVersion().empty() && registry_.canaryVersion() != stable) {
        Slot canarySlot;
        if (loadSlot(registry_.canaryVersion(), canarySlot)) slots_[registry_.canaryVersion()] = canarySlot;
    }
    ready_ = true;
    fallback_ = false;
    source_ = "learned_linear";
    modelVersion_ = stableSlot.modelVersion;
    trainLabel_ = stableSlot.trainLabel;
    detail_ = "loaded decision_model versions=" + std::to_string(slots_.size());
}

bool DecisionFusion::fuse(const std::unordered_map<std::string, double>& taskScores, const std::string& version,
                          double& out) const {
    const Slot* slot = slotFor(version);
    if (slot == nullptr) return false;
    double total = slot->bias;
    for (const auto& task : kDefaultTasks) {
        auto weightIt = slot->weights.find(task);
        if (weightIt == slot->weights.end()) continue;
        auto scoreIt = taskScores.find(task);
        double score = scoreIt == taskScores.end() ? 0.0 : scoreIt->second;
        total += weightIt->second * score;
    }
    out = total;
    return true;
}

bool DecisionFusion::loadSlot(const std::string& version, Slot& out) const {
    if (version.empty() || version == "mock-0.1.0") return false;
    std::string raw = readFile(root_ + "/" + version + "/decision_model.json");
    if (raw.empty()) return false;
    json::Value node;
    try {
        node = json::parse(raw);
    } catch (...) {
        return false;
    }
    if (node.get("format").asString() != "decision_linear_v1") return false;
    out.modelVersion = node.get("model_version").asString("unknown");
    out.trainLabel = node.get("train_label").asString();
    out.bias = node.get("bias").asDouble();
    for (const auto& task : kDefaultTasks) {
        out.weights[task] = node.get("weights").get(task).asDouble();
    }
    return true;
}

const DecisionFusion::Slot* DecisionFusion::slotFor(const std::string& version) const {
    auto it = slots_.find(version);
    if (it != slots_.end()) return &it->second;
    it = slots_.find(activeVersion_);
    return it == slots_.end() ? nullptr : &it->second;
}

RankService::RankService(int limit, OnlineRankModel& model, DecisionFusion& fusion,
                         const ArtifactRegistry& registry)
    : limit_(limit), model_(model), fusion_(fusion), registry_(registry) {}

std::vector<Candidate> RankService::rank(std::vector<Candidate> candidates, const UserProfile& user,
                                         const FeatureSnapshot& snapshot,
                                         const std::unordered_map<std::string, double>& weights,
                                         const std::string& channel, bool useDecisionModel) {
    const std::unordered_map<std::string, double> effectiveWeights =
        weights.empty() ? defaultWeights() : weights;
    std::string version = registry_.assign(user.id).version;
    bool applied = false;
    if (model_.ready()) {
        applied = true;
        for (size_t i = 0; i < candidates.size(); ++i) {
            std::unordered_map<std::string, double> scores;
            if (!model_.predict(user, candidates[i], snapshot, channel, version, static_cast<int>(i) + 1, scores)) {
                applied = false;
                break;
            }
            double fused = fuseScores(user.id, scores, effectiveWeights, useDecisionModel, version);
            candidates[i].rankScores.clear();
            for (const auto& entry : scores) candidates[i].rankScores[entry.first] = round4(entry.second);
            candidates[i].finalScore = round4(fused + stableNoise(user.id, candidates[i].drama.id));
        }
    }
    if (!applied) {
        for (auto& candidate : candidates) {
            double affinity = candidate.genreAffinity;
            double heat = candidate.drama.heatPrior;
            double recallScore = clamp01(candidate.recallScore);
            double newness = candidate.drama.isNew ? 1.0 : 0.0;
            const double midpoint = 120000.0;
            double distance = std::fabs(static_cast<double>(candidate.episode.durationMs) - midpoint);
            double sweet = clamp01(1.0 - distance / midpoint);
            double continuation = snapshot.progress(user.id, candidate.drama.id) > 0 ? 1.0 : 0.3;
            std::unordered_map<std::string, double> scores;
            scores["click"] = sigmoid(1.60 * affinity + 0.80 * heat + 0.50 * recallScore + 0.20 * newness - 0.60);
            scores["valid_play"] = sigmoid(1.30 * affinity + 0.70 * heat + 0.40 * recallScore + 0.30 * newness - 0.40);
            scores["finish"] = sigmoid(1.10 * affinity + 0.50 * heat + 0.30 * sweet + 0.20 * continuation - 0.25);
            scores["next_ep"] = sigmoid(1.40 * affinity + 0.60 * heat + 0.50 * continuation + 0.20 * recallScore - 0.70);
            double fused = fuseScores(user.id, scores, effectiveWeights, useDecisionModel, version);
            candidate.rankScores.clear();
            for (const auto& entry : scores) candidate.rankScores[entry.first] = round4(entry.second);
            candidate.finalScore = round4(fused + stableNoise(user.id, candidate.drama.id));
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (a.finalScore == b.finalScore) return a.drama.id < b.drama.id;
        return a.finalScore > b.finalScore;
    });
    if (limit_ > 0 && static_cast<int>(candidates.size()) > limit_) candidates.resize(limit_);
    return candidates;
}

double RankService::fuseScores(const std::string&, const std::unordered_map<std::string, double>& scores,
                               const std::unordered_map<std::string, double>& weights, bool useDecisionModel,
                               const std::string& version) {
    if (useDecisionModel && fusion_.ready()) {
        double fused = 0.0;
        if (fusion_.fuse(scores, version, fused)) return fused;
    }
    double total = 0.0;
    for (const auto& task : kDefaultTasks) {
        auto weightIt = weights.find(task);
        double weight = weightIt == weights.end() ? defaultWeights()[task] : weightIt->second;
        auto scoreIt = scores.find(task);
        total += weight * (scoreIt == scores.end() ? 0.0 : scoreIt->second);
    }
    return total;
}

}  // namespace rec
