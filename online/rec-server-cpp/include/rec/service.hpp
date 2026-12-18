// 模块：推荐主链路
// 作用：编排 实验 → 特征 → 召回 → 粗排 → 精排 → 重排，输出契约一致的响应。
#pragma once

#include <memory>
#include <string>

#include "rec/artifact.hpp"
#include "rec/experiment.hpp"
#include "rec/feature.hpp"
#include "rec/json.hpp"
#include "rec/metrics.hpp"
#include "rec/rank.hpp"
#include "rec/recall.hpp"
#include "rec/types.hpp"

namespace rec {

class PrerankService {
public:
    PrerankService(int limit, const std::vector<std::string>& blacklist);
    std::vector<Candidate> build(const std::vector<ChannelResult>& channels, const UserProfile& user,
                                 const FeatureSnapshot& snapshot) const;

private:
    int limit_;
    std::vector<std::string> blacklist_;
};

class RerankService {
public:
    RerankService(int maxPerGenre, int maxNewSlots);
    std::vector<Candidate> rerank(const std::vector<Candidate>& ranked, int limit) const;

private:
    int maxPerGenre_;
    int maxNewSlots_;
};

class Recommender {
public:
    Recommender(Config config, InMemoryMetrics& metrics);

    void bootstrap();
    void reload();

    Response recommend(const Request& request);
    json::Value health();
    json::Value versionInfo();
    json::Value reloadInfo();
    const Config& config() const { return config_; }

private:
    std::vector<Item> toItems(const std::vector<Candidate>& candidates) const;

    Config config_;
    InMemoryMetrics& metrics_;
    std::unique_ptr<ArtifactRegistry> registry_;
    std::unique_ptr<FeatureCache> cache_;
    std::unique_ptr<LocalFeatureStore> localStore_;
    std::unique_ptr<ArtifactFeatureStore> artifactStore_;
    std::unique_ptr<ExperimentService> experiments_;
    std::unique_ptr<IndexHolder> indexHolder_;
    std::unique_ptr<GenerativeClient> generative_;
    std::unique_ptr<RecallOrchestrator> orchestrator_;
    std::unique_ptr<OnlineRankModel> onlineModel_;
    std::unique_ptr<DecisionFusion> decisionFusion_;
    std::unique_ptr<RankService> rankService_;
    std::unique_ptr<PrerankService> prerank_;
    std::unique_ptr<RerankService> rerank_;
};

}  // namespace rec
