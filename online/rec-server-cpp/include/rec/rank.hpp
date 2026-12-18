// 模块：在线精排
// 作用：hashed 多任务线性模型 + 决策融合 + P0 规则兜底。
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "rec/artifact.hpp"
#include "rec/feature.hpp"
#include "rec/types.hpp"

namespace rec {

class OnlineRankModel {
public:
    OnlineRankModel(std::string root, const ArtifactRegistry& registry, ArtifactFeatureStore& store);
    void reload();

    bool ready() const { return ready_; }
    bool fallback() const { return fallback_; }
    std::string source() const { return source_; }
    std::string modelVersion() const { return modelVersion_; }
    std::string featureVersion() const { return featureVersion_; }
    std::string detail() const { return detail_; }
    int dimension() const { return dimension_; }

    bool predict(const UserProfile& user, const Candidate& candidate, const FeatureSnapshot& snapshot,
                 const std::string& channel, const std::string& version, int pos,
                 std::unordered_map<std::string, double>& out);

private:
    struct Slot {
        std::string modelVersion;
        std::string featureVersion;
        int dimension = 0;
        std::vector<std::string> tasks;
        std::unordered_map<std::string, std::unordered_map<int, double>> weights;
        std::unordered_map<std::string, DramaStat> dramaStats;
        std::unordered_map<std::string, int> recentFinish;
    };

    bool loadSlot(const std::string& version, Slot& out) const;
    const Slot* slotFor(const std::string& version) const;
    std::vector<std::string> featureNames(const UserProfile& user, const Candidate& candidate,
                                          const FeatureSnapshot& snapshot, const std::string& channel,
                                          const std::string& version, const Slot& slot, int pos);

    std::string root_;
    const ArtifactRegistry& registry_;
    ArtifactFeatureStore& store_;
    bool ready_ = false;
    bool fallback_ = false;
    std::string source_ = "p0_rules";
    std::string modelVersion_ = "p0-rules";
    std::string featureVersion_ = "none";
    std::string detail_ = "not_loaded";
    int dimension_ = 0;
    std::string activeVersion_;
    std::unordered_map<std::string, Slot> slots_;
};

class DecisionFusion {
public:
    DecisionFusion(std::string root, const ArtifactRegistry& registry);
    void reload();

    bool ready() const { return ready_; }
    bool fallback() const { return fallback_; }
    std::string source() const { return ready_ ? source_ : "exp_rank_fusion"; }
    std::string modelVersion() const { return modelVersion_; }
    std::string trainLabel() const { return trainLabel_; }
    std::string detail() const { return detail_; }

    bool fuse(const std::unordered_map<std::string, double>& taskScores, const std::string& version,
              double& out) const;

private:
    struct Slot {
        std::string modelVersion;
        std::string trainLabel;
        std::unordered_map<std::string, double> weights;
        double bias = 0.0;
    };

    bool loadSlot(const std::string& version, Slot& out) const;
    const Slot* slotFor(const std::string& version) const;

    std::string root_;
    const ArtifactRegistry& registry_;
    bool ready_ = false;
    bool fallback_ = false;
    std::string source_ = "exp_rank_fusion";
    std::string modelVersion_ = "none";
    std::string trainLabel_;
    std::string detail_ = "not_loaded";
    std::string activeVersion_;
    std::unordered_map<std::string, Slot> slots_;
};

class RankService {
public:
    RankService(int limit, OnlineRankModel& model, DecisionFusion& fusion, const ArtifactRegistry& registry);

    std::vector<Candidate> rank(std::vector<Candidate> candidates, const UserProfile& user,
                                const FeatureSnapshot& snapshot,
                                const std::unordered_map<std::string, double>& weights,
                                const std::string& channel, bool useDecisionModel);

private:
    double fuseScores(const std::string& userId, const std::unordered_map<std::string, double>& scores,
                      const std::unordered_map<std::string, double>& weights, bool useDecisionModel,
                      const std::string& version);

    int limit_;
    OnlineRankModel& model_;
    DecisionFusion& fusion_;
    const ArtifactRegistry& registry_;
};

}  // namespace rec
