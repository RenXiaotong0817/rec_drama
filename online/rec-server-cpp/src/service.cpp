#include "rec/service.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <set>
#include <unordered_set>

namespace rec {
namespace {

double clamp01(double value) { return std::max(0.0, std::min(1.0, value)); }

double round4(double value) { return std::round(value * 10000.0) / 10000.0; }

bool contains(const std::vector<std::string>& list, const std::string& value) {
    return std::find(list.begin(), list.end(), value) != list.end();
}

}  // namespace

PrerankService::PrerankService(int limit, const std::vector<std::string>& blacklist)
    : limit_(limit), blacklist_(blacklist) {}

std::vector<Candidate> PrerankService::build(const std::vector<ChannelResult>& channels, const UserProfile& user,
                                             const FeatureSnapshot& snapshot) const {
    struct Merged {
        double score = 0.0;
        std::vector<std::string> tags;
    };
    std::unordered_map<std::string, Merged> merged;
    std::vector<std::string> order;
    for (const auto& channel : channels) {
        for (const auto& scored : channel.items) {
            auto it = merged.find(scored.dramaId);
            if (it == merged.end()) {
                merged[scored.dramaId] = Merged{};
                order.push_back(scored.dramaId);
                it = merged.find(scored.dramaId);
            }
            it->second.score = std::max(it->second.score, scored.score);
            if (!contains(it->second.tags, channel.channel)) it->second.tags.push_back(channel.channel);
        }
    }

    std::vector<Candidate> candidates;
    for (const auto& dramaId : order) {
        if (contains(blacklist_, dramaId)) continue;
        const Drama* drama = snapshot.drama(dramaId);
        if (drama == nullptr) continue;
        Episode episode;
        if (!snapshot.nextEpisode(user.id, dramaId, episode)) continue;
        const Merged& entry = merged[dramaId];
        Candidate candidate;
        candidate.drama = *drama;
        candidate.episode = episode;
        candidate.recallScore = entry.score;
        candidate.genreAffinity = snapshot.genreAffinity(user.id, drama->genre);
        candidate.recallTags = entry.tags;
        candidate.prerankScore =
            0.55 * clamp01(entry.score) + 0.25 * drama->heatPrior + 0.20 * candidate.genreAffinity;
        candidates.push_back(std::move(candidate));
    }

    std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (a.prerankScore == b.prerankScore) return a.drama.id < b.drama.id;
        return a.prerankScore > b.prerankScore;
    });
    if (limit_ > 0 && static_cast<int>(candidates.size()) > limit_) candidates.resize(limit_);
    return candidates;
}

RerankService::RerankService(int maxPerGenre, int maxNewSlots)
    : maxPerGenre_(maxPerGenre <= 0 ? 3 : maxPerGenre), maxNewSlots_(std::max(0, maxNewSlots)) {}

std::vector<Candidate> RerankService::rerank(const std::vector<Candidate>& ranked, int limit) const {
    std::vector<Candidate> selected;
    std::set<std::string> selectedDramas;
    std::unordered_map<std::string, int> genreCounts;
    int newCount = 0;
    for (int pass = 0; pass < 2 && static_cast<int>(selected.size()) < limit; ++pass) {
        for (const auto& candidate : ranked) {
            if (static_cast<int>(selected.size()) >= limit) break;
            if (selectedDramas.count(candidate.drama.id) > 0) continue;
            selectedDramas.insert(candidate.drama.id);
            bool genreBlocked = pass == 0 && genreCounts[candidate.drama.genre] >= maxPerGenre_;
            bool newBlocked = pass == 0 && candidate.drama.isNew && newCount >= maxNewSlots_;
            if (genreBlocked || newBlocked) {
                selectedDramas.erase(candidate.drama.id);
                continue;
            }
            selected.push_back(candidate);
            ++genreCounts[candidate.drama.genre];
            if (candidate.drama.isNew) ++newCount;
        }
    }
    return selected;
}

Recommender::Recommender(Config config, InMemoryMetrics& metrics) : config_(std::move(config)), metrics_(metrics) {
    registry_ = std::make_unique<ArtifactRegistry>(config_.artifactsDir, &metrics_);
    cache_ = std::make_unique<FeatureCache>();
    localStore_ = std::make_unique<LocalFeatureStore>(config_.dataDir);
    artifactStore_ = std::make_unique<ArtifactFeatureStore>(config_.artifactsDir, *cache_, *registry_);
    experiments_ = std::make_unique<ExperimentService>(config_.experimentConfig);
    indexHolder_ = std::make_unique<IndexHolder>(config_.artifactsDir, *registry_);
    generative_ = std::make_unique<GenerativeClient>(config_.artifactsDir, *registry_);
    orchestrator_ = std::make_unique<RecallOrchestrator>(*indexHolder_, *generative_, config_.defaultRecallQuota,
                                                         config_.recallTimeoutMs);
    onlineModel_ = std::make_unique<OnlineRankModel>(config_.artifactsDir, *registry_, *artifactStore_);
    decisionFusion_ = std::make_unique<DecisionFusion>(config_.artifactsDir, *registry_);
    rankService_ = std::make_unique<RankService>(config_.rankLimit, *onlineModel_, *decisionFusion_, *registry_);
    prerank_ = std::make_unique<PrerankService>(config_.prerankLimit, config_.blacklistDramas);
    rerank_ = std::make_unique<RerankService>(config_.maxPerGenre, config_.maxNewDramaSlots);
}

void Recommender::bootstrap() {
    registry_->reload();
    experiments_->reload();
    localStore_->reload();
    artifactStore_->reload();
    indexHolder_->reload();
    onlineModel_->reload();
    decisionFusion_->reload();
    generative_->reload();
}

void Recommender::reload() {
    cache_->clear();
    registry_->reload();
    experiments_->reload();
    localStore_->reload();
    artifactStore_->reload();
    indexHolder_->reload();
    onlineModel_->reload();
    decisionFusion_->reload();
    generative_->reload();
}

Response Recommender::recommend(const Request& request) {
    auto start = std::chrono::steady_clock::now();
    std::string userId = util::trim(request.userId);
    if (userId.empty()) throw std::invalid_argument("user_id is required");
    std::string channel = util::trim(request.channel);
    if (channel.empty()) channel = "feed";
    int limit = request.hasLimit ? request.limit : config_.defaultPageSize;
    limit = std::max(1, std::min(50, limit));

    const FeatureSnapshot& snapshot = localStore_->snapshot();
    UserProfile user = snapshot.userOrAnonymous(userId);
    ExperimentSelection selection = experiments_->select(userId);
    Assignment assignment = registry_->assign(userId);

    std::vector<std::string> degradeReasons;
    if (!snapshot.hasUser(userId)) degradeReasons.push_back("user_profile_miss");
    if (!onlineModel_->ready() && onlineModel_->fallback()) degradeReasons.push_back("rank_model_fallback");

    RecallResult recallResult =
        orchestrator_->recall(user, snapshot, selection.recallQuotas, channel, assignment.version);
    degradeReasons.insert(degradeReasons.end(), recallResult.degradeReasons.begin(), recallResult.degradeReasons.end());
    auto recallDone = std::chrono::steady_clock::now();

    std::vector<Candidate> candidates = prerank_->build(recallResult.channels, user, snapshot);
    auto prerankDone = std::chrono::steady_clock::now();

    if (candidates.empty()) {
        degradeReasons.push_back("empty_after_prerank");
        RecallResult fallback = orchestrator_->popularFallback(user, snapshot, config_.rankLimit, channel);
        candidates = prerank_->build(fallback.channels, user, snapshot);
        for (const auto& fallbackChannel : fallback.channels) recallResult.channels.push_back(fallbackChannel);
        for (const auto& reason : fallback.degradeReasons) recallResult.degradeReasons.push_back(reason);
    }

    std::vector<Candidate> ranked = rankService_->rank(candidates, user, snapshot, selection.rankWeights, channel,
                                                       selection.useDecisionModel());
    auto rankDone = std::chrono::steady_clock::now();
    std::vector<Candidate> finalCandidates = rerank_->rerank(ranked, limit);
    auto rerankDone = std::chrono::steady_clock::now();

    if (finalCandidates.empty()) degradeReasons.push_back("empty_after_rerank");

    Response response;
    response.traceId = util::randomHex(16);
    response.expBucket = selection.expBucket;
    response.expBuckets = selection.layerBuckets;
    response.modelVersion = assignment.version;
    response.artifactRole = assignment.role;
    response.items = toItems(finalCandidates);
    response.degradeFlag = !degradeReasons.empty();
    response.degradeReasons = degradeReasons;

    long long totalLatencyMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    std::string rankBucket;
    for (const auto& entry : selection.layerBuckets) {
        if (entry.first == "rank_fusion") rankBucket = entry.second;
    }
    metrics_.record(totalLatencyMs, response.degradeFlag, response.items.empty(), channel, rankBucket);

    if (request.debug) {
        response.hasDebug = true;
        response.debug.latencyMs = totalLatencyMs;
        response.debug.recallSizes = recallResult.sizes();
        response.debug.recallMaxLatencyMs = recallResult.maxLatencyMs();
        response.debug.prerankMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(prerankDone - recallDone).count();
        response.debug.rankMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(rankDone - prerankDone).count();
        response.debug.rerankMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(rerankDone - rankDone).count();
        response.debug.rankWeights = selection.rankWeights;
        response.debug.experimentVersion = experiments_->version();
        response.debug.totalTimeoutMs = config_.totalTimeoutMs;
    }
    return response;
}

std::vector<Item> Recommender::toItems(const std::vector<Candidate>& candidates) const {
    std::vector<Item> items;
    items.reserve(candidates.size());
    for (const auto& candidate : candidates) {
        Item item;
        item.dramaId = candidate.drama.id;
        item.dramaTitle = candidate.drama.title;
        item.genre = candidate.drama.genre;
        item.episodeId = candidate.episode.id;
        item.episodeNo = candidate.episode.epNo;
        item.score = round4(candidate.finalScore);
        item.recallTags = candidate.recallTags;
        item.rankScores = candidate.rankScores;
        items.push_back(std::move(item));
    }
    return items;
}

json::Value Recommender::health() {
    const FeatureSnapshot& snapshot = localStore_->snapshot();
    json::Value body = json::Value::objectValue();
    body.set("status", json::Value::of("UP"));
    body.set("model_version", json::Value::of(registry_->version()));
    body.set("index_version", json::Value::of(registry_->indexVersion()));
    body.set("experiment_version", json::Value::of(experiments_->version()));
    body.set("rank_model_version", json::Value::of(onlineModel_->modelVersion()));
    body.set("rank_model_source", json::Value::of(onlineModel_->source()));
    body.set("rank_model_fallback", json::Value::of(onlineModel_->fallback() || !onlineModel_->ready()));
    body.set("feature_store_version", json::Value::of(artifactStore_->featureVersion()));
    body.set("feature_store_source", json::Value::of(artifactStore_->source()));
    body.set("feature_store_fallback", json::Value::of(artifactStore_->fallback() || !artifactStore_->ready()));
    body.set("index_type", json::Value::of(indexHolder_->indexType()));
    body.set("vector_index_version", json::Value::of(indexHolder_->indexVersion()));
    body.set("index_fallback", json::Value::of(indexHolder_->fallback() || !indexHolder_->ready()));
    body.set("stable_version", json::Value::of(registry_->version()));
    if (!registry_->canaryVersion().empty()) {
        body.set("canary_version", json::Value::of(registry_->canaryVersion()));
    }
    body.set("canary_traffic", json::Value::of(registry_->canaryTraffic()));
    body.set("users", json::Value::of(snapshot.userCount()));
    body.set("dramas", json::Value::of(snapshot.dramaCount()));
    body.set("episodes", json::Value::of(snapshot.episodeCount()));
    body.set("data_loaded_at", json::Value::of(snapshot.loadedAt));
    body.set("checked_at", json::Value::of(util::nowIso()));
    return body;
}

json::Value Recommender::versionInfo() {
    json::Value body = registry_->versionInfo();
    body.set("service", json::Value::of("rec-server-cpp"));
    body.set("config_version", json::Value::of(experiments_->version()));
    body.set("data_dir", json::Value::of(config_.dataDir));
    body.set("artifacts_dir", json::Value::of(config_.artifactsDir));
    body.set("experiment_config", json::Value::of(config_.experimentConfig));
    body.set("rank_model_version", json::Value::of(onlineModel_->modelVersion()));
    body.set("rank_model_source", json::Value::of(onlineModel_->source()));
    body.set("rank_model_fallback", json::Value::of(onlineModel_->fallback() || !onlineModel_->ready()));
    body.set("rank_model_feature_version", json::Value::of(onlineModel_->featureVersion()));
    body.set("rank_model_detail", json::Value::of(onlineModel_->detail()));
    body.set("decision_model_version", json::Value::of(decisionFusion_->modelVersion()));
    body.set("decision_model_source", json::Value::of(decisionFusion_->source()));
    body.set("decision_model_fallback", json::Value::of(decisionFusion_->fallback() || !decisionFusion_->ready()));
    body.set("decision_model_ready", json::Value::of(decisionFusion_->ready()));
    body.set("decision_model_train_label", json::Value::of(decisionFusion_->trainLabel()));
    body.set("decision_model_detail", json::Value::of(decisionFusion_->detail()));
    body.set("feature_store_version", json::Value::of(artifactStore_->featureVersion()));
    body.set("feature_store_source", json::Value::of(artifactStore_->source()));
    body.set("feature_store_fallback", json::Value::of(artifactStore_->fallback() || !artifactStore_->ready()));
    body.set("feature_store_as_of", json::Value::of(artifactStore_->asOf()));
    body.set("index_type", json::Value::of(indexHolder_->indexType()));
    body.set("vector_index_version", json::Value::of(indexHolder_->indexVersion()));
    body.set("index_fallback", json::Value::of(indexHolder_->fallback() || !indexHolder_->ready()));
    body.set("generative_source", json::Value::of(generative_->source()));
    body.set("generative_version", json::Value::of(generative_->version()));
    body.set("generative_ready", json::Value::of(generative_->ready()));
    body.set("generative_drama_count", json::Value::of(generative_->dramaCount()));
    body.set("generative_detail", json::Value::of(generative_->detail()));
    return body;
}

json::Value Recommender::reloadInfo() {
    json::Value body = json::Value::objectValue();
    body.set("status", json::Value::of("reloaded"));
    body.set("model_version", json::Value::of(registry_->version()));
    body.set("index_version", json::Value::of(registry_->indexVersion()));
    body.set("rank_model_source", json::Value::of(onlineModel_->source()));
    body.set("rank_model_fallback", json::Value::of(onlineModel_->fallback() || !onlineModel_->ready()));
    body.set("decision_model_source", json::Value::of(decisionFusion_->source()));
    body.set("decision_model_fallback", json::Value::of(decisionFusion_->fallback() || !decisionFusion_->ready()));
    body.set("decision_model_ready", json::Value::of(decisionFusion_->ready()));
    body.set("feature_store_source", json::Value::of(artifactStore_->source()));
    body.set("feature_store_fallback", json::Value::of(artifactStore_->fallback() || !artifactStore_->ready()));
    body.set("index_type", json::Value::of(indexHolder_->indexType()));
    body.set("stable_version", json::Value::of(registry_->version()));
    if (!registry_->canaryVersion().empty()) {
        body.set("canary_version", json::Value::of(registry_->canaryVersion()));
    }
    body.set("canary_traffic", json::Value::of(registry_->canaryTraffic()));
    body.set("generative_source", json::Value::of(generative_->source()));
    body.set("generative_ready", json::Value::of(generative_->ready()));
    body.set("checked_at", json::Value::of(util::nowIso()));
    return body;
}

}  // namespace rec
