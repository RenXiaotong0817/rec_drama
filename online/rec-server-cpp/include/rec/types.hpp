// 模块：领域模型与配置
// 作用：与 Java model/*.java、RecProperties 对齐的 C++ 结构体。
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace rec {

struct Config {
    std::string addr = ":8080";
    std::string dataDir = "./data/seed";
    std::string artifactsDir = "./artifacts";
    std::string experimentConfig = "./conf/local/exp_layers.yaml";
    std::string adminToken = "local-admin-token";
    int totalTimeoutMs = 120;
    int recallTimeoutMs = 40;
    int recallThreads = 8;
    int defaultRecallQuota = 30;
    int prerankLimit = 240;
    int rankLimit = 120;
    int defaultPageSize = 10;
    int maxPerGenre = 3;
    int maxNewDramaSlots = 3;
    std::vector<std::string> blacklistDramas;

    static Config load(const std::string& path);
};

struct Drama {
    std::string id;
    std::string title;
    std::string genre;
    std::string seriesStatus;
    std::string onlineTime;
    double heatPrior = 0.0;
    int episodeCount = 0;
    bool isNew = false;
};

struct Episode {
    std::string id;
    std::string dramaId;
    int epNo = 0;
    long long durationMs = 0;
    std::string title;
};

struct UserProfile {
    std::string id;
    std::string gender;
    std::string ageBucket;
    std::string cityLevel;
    std::vector<std::string> declaredGenres;
    std::vector<std::string> newsInterestTags;
    int activeDays1 = 0;
    int activeDays7 = 0;
    int activeDays30 = 0;
    double followRate = 0.0;
    std::vector<std::string> longTermDramaIds;
    std::vector<std::string> sessionDramaIds;

    static UserProfile anonymous(const std::string& userId);
    bool cold() const { return activeDays30 <= 2; }
};

struct FeatureSnapshot {
    std::unordered_map<std::string, UserProfile> users;
    std::unordered_map<std::string, Drama> dramas;
    std::unordered_map<std::string, std::vector<Episode>> episodesByDrama;
    std::unordered_map<std::string, std::unordered_map<std::string, int>> progressByUser;
    std::unordered_map<std::string, std::unordered_map<std::string, double>> genreAffinityByUser;
    std::string loadedAt;

    UserProfile userOrAnonymous(const std::string& userId) const;
    bool hasUser(const std::string& userId) const;
    const Drama* drama(const std::string& dramaId) const;
    const std::vector<Episode>* episodesOf(const std::string& dramaId) const;
    int progress(const std::string& userId, const std::string& dramaId) const;
    bool nextEpisode(const std::string& userId, const std::string& dramaId, Episode& out) const;
    double genreAffinity(const std::string& userId, const std::string& genre) const;
    int progressSize(const std::string& userId) const;
    int userCount() const { return static_cast<int>(users.size()); }
    int dramaCount() const { return static_cast<int>(dramas.size()); }
    int episodeCount() const;
};

struct ScoredDrama {
    std::string dramaId;
    double score = 0.0;
    std::string channel;
};

struct Candidate {
    Drama drama;
    Episode episode;
    double recallScore = 0.0;
    double genreAffinity = 0.0;
    double prerankScore = 0.0;
    double finalScore = 0.0;
    std::vector<std::string> recallTags;
    std::unordered_map<std::string, double> rankScores;
};

struct Request {
    std::string userId;
    std::string channel;
    std::string device;
    int limit = 0;
    bool hasLimit = false;
    std::string cursor;
    bool debug = false;
};

struct Item {
    std::string dramaId;
    std::string dramaTitle;
    std::string genre;
    std::string episodeId;
    int episodeNo = 0;
    double score = 0.0;
    std::vector<std::string> recallTags;
    std::unordered_map<std::string, double> rankScores;
};

struct DebugInfo {
    long long latencyMs = 0;
    std::unordered_map<std::string, int> recallSizes;
    long long recallMaxLatencyMs = 0;
    long long prerankMs = 0;
    long long rankMs = 0;
    long long rerankMs = 0;
    std::unordered_map<std::string, double> rankWeights;
    std::string experimentVersion;
    int totalTimeoutMs = 0;
};

struct Response {
    std::string traceId;
    std::string expBucket;
    std::vector<std::pair<std::string, std::string>> expBuckets;
    std::string modelVersion;
    std::string artifactRole;
    std::vector<Item> items;
    bool degradeFlag = false;
    std::vector<std::string> degradeReasons;
    bool hasDebug = false;
    DebugInfo debug;
};

// 工具函数
namespace util {
uint64_t fnv1a(const std::string& value);
uint32_t javaHash(const std::string& value);
uint32_t javaFloorMod(int32_t value, uint32_t mod);
std::vector<std::string> split(const std::string& value, char delimiter);
std::string trim(const std::string& value);
std::vector<double> normalize(const std::vector<double>& vec);
double dot(const std::vector<double>& a, const std::vector<double>& b);
std::string nowIso();
long long nowMillis();
std::string randomHex(size_t bytes);
}  // namespace util

}  // namespace rec
