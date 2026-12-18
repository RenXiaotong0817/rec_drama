#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "rec/experiment.hpp"
#include "rec/recall.hpp"
#include "rec/rank.hpp"
#include "rec/service.hpp"
#include "rec/types.hpp"
#include "rec/yamlmini.hpp"

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << std::endl;
    }
}

bool exists(const std::string& path) { return std::ifstream(path).good(); }

std::string readTrimmed(const std::string& path) {
    std::ifstream file(path);
    std::string value;
    std::getline(file, value);
    while (!value.empty() && (value.back() == '\r' || value.back() == ' ')) value.pop_back();
    return value;
}

std::string findSeedDir() {
    const std::vector<std::string> candidates = {"../../data/seed", "../data/seed", "./data/seed", "data/seed"};
    for (const auto& candidate : candidates) {
        if (exists(candidate + "/dramas.csv")) return candidate;
    }
    return "";
}

std::string findArtifactsDir() {
    const std::vector<std::string> candidates = {"../../artifacts", "../artifacts", "./artifacts", "artifacts"};
    for (const auto& candidate : candidates) {
        std::string version = readTrimmed(candidate + "/current");
        if (!version.empty() && exists(candidate + "/" + version + "/manifest.json")) return candidate;
    }
    return "";
}

std::string findExperimentConfig(const std::string& seedDir) {
    const std::string prefix = seedDir.substr(0, seedDir.find("data/seed"));
    const std::string candidate = prefix + "conf/local/exp_layers.yaml";
    return exists(candidate) ? candidate : "";
}

rec::Config buildConfig(const std::string& seedDir, const std::string& artifactsDir, const std::string& experiment) {
    rec::Config config;
    config.dataDir = seedDir;
    config.artifactsDir = artifactsDir;
    config.experimentConfig = experiment;
    return config;
}

void testRecallDeduplicates() {
    rec::UserProfile user = rec::UserProfile::anonymous("u0001");
    rec::ArtifactRegistry registry("../../artifacts", nullptr);
    registry.reload();
    rec::GenerativeClient generative("../../artifacts", registry);
    rec::IndexHolder index("../../artifacts", registry);
    rec::RecallOrchestrator orchestrator(index, generative, 30, 40);
    rec::RecallResult result = orchestrator.recall(user, rec::FeatureSnapshot(), {}, "feed", registry.version());
    check(result.channels.size() >= 1, "expect recall channels");
    for (const auto& channel : result.channels) {
        std::vector<std::string> seen;
        for (const auto& scored : channel.items) {
            for (const auto& existing : seen) check(existing != scored.dramaId, "duplicate drama in " + channel.channel);
            seen.push_back(scored.dramaId);
        }
    }
}

void testPrerankFilters() {
    rec::LocalFeatureStore store("../../data/seed");
    store.reload();
    const rec::FeatureSnapshot& snapshot = store.snapshot();
    rec::UserProfile user = snapshot.userOrAnonymous("u0001");

    rec::ChannelResult channel;
    channel.channel = "popular";
    std::vector<std::string> ids;
    for (const auto& entry : snapshot.dramas) {
        rec::ScoredDrama scored;
        scored.dramaId = entry.first;
        scored.score = 0.5;
        scored.channel = "popular";
        channel.items.push_back(scored);
        ids.push_back(entry.first);
    }
    rec::PrerankService prerank(10, {ids.at(0), ids.at(1)});
    std::vector<rec::Candidate> candidates = prerank.build({channel}, user, snapshot);
    check(candidates.size() == 10, "prerank limit applied");
    for (const auto& candidate : candidates) {
        check(candidate.drama.id != ids.at(0), "blacklisted drama filtered");
        check(candidate.drama.id != ids.at(1), "blacklisted drama filtered");
        check(!candidate.episode.id.empty(), "candidate keeps next episode");
    }
}

void testRerankDiversity() {
    std::vector<rec::Candidate> ranked;
    std::vector<std::string> genres = {"都市", "都市", "都市", "都市", "甜宠", "甜宠"};
    for (size_t i = 0; i < genres.size(); ++i) {
        rec::Candidate candidate;
        candidate.drama.id = "d" + std::to_string(i);
        candidate.drama.genre = genres[i];
        candidate.drama.isNew = i % 2 == 0;
        candidate.finalScore = 1.0 - 0.1 * static_cast<double>(i);
        ranked.push_back(candidate);
    }
    rec::RerankService rerank(2, 3);
    std::vector<rec::Candidate> selected = rerank.rerank(ranked, 4);
    check(selected.size() == 4, "rerank fills requested size");
    int genreCount = 0;
    for (const auto& candidate : selected) {
        if (candidate.drama.genre == "都市") ++genreCount;
    }
    check(genreCount == 2, "genre cap respected in constrained pass");
}

void testRecommendPipeline(const std::string& seedDir, const std::string& artifactsDir, const std::string& experiment) {
    rec::Config config = buildConfig(seedDir, artifactsDir, experiment);
    rec::InMemoryMetrics metrics;
    rec::Recommender recommender(config, metrics);
    recommender.bootstrap();

    rec::Request request;
    request.userId = "u0001";
    request.limit = 5;
    request.hasLimit = true;
    request.channel = "feed";
    request.debug = true;
    rec::Response response = recommender.recommend(request);
    check(response.items.size() == 5, "expect five recommendations");
    check(!response.traceId.empty(), "trace id generated");
    check(response.hasDebug, "debug payload present");

    rec::Request anonymous;
    anonymous.userId = "cold-start-user";
    rec::Response cold = recommender.recommend(anonymous);
    check(!cold.items.empty(), "cold start returns fallback items");
    check(cold.degradeFlag, "cold start flagged as degraded");

    bool threw = false;
    try {
        rec::Request invalid;
        recommender.recommend(invalid);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "missing user_id rejects request");

    rec::json::Value version = recommender.versionInfo();
    check(!version.get("rank_model_fallback").asBool(true), "rank model loads from artifacts");
    check(!version.get("index_fallback").asBool(true), "vector index loads from artifacts");
    check(version.get("generative_ready").asBool(false), "generative artifacts ready");
}

}  // namespace

int main() {
    std::string seedDir = findSeedDir();
    std::string artifactsDir = findArtifactsDir();
    if (seedDir.empty() || artifactsDir.empty()) {
        std::cout << "SKIP core tests: seed or artifacts directory not found" << std::endl;
        return 0;
    }
    std::string experiment = findExperimentConfig(seedDir);
    testRecallDeduplicates();
    testPrerankFilters();
    testRerankDiversity();
    testRecommendPipeline(seedDir, artifactsDir, experiment);
    if (failures != 0) {
        std::cerr << failures << " test(s) failed" << std::endl;
        return 1;
    }
    std::cout << "all core tests passed" << std::endl;
    return 0;
}
