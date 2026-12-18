#include "rec/recall.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <set>
#include <sstream>

namespace rec {
namespace {

const std::vector<std::string> kGenreSpace = {"都市", "古装", "悬疑", "甜宠", "逆袭", "年代", "脑洞", "家庭"};

struct Hit {
    std::string id;
    double score = 0.0;
};

std::string readFile(const std::string& path) {
    std::ifstream file(path);
    if (!file) return {};
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

std::vector<std::string> historyIds(const UserProfile& user) {
    std::vector<std::string> ids = user.sessionDramaIds;
    ids.insert(ids.end(), user.longTermDramaIds.begin(), user.longTermDramaIds.end());
    return ids;
}

double cosine(const std::vector<double>& a, const std::vector<double>& b) {
    size_t n = std::min(a.size(), b.size());
    double dotSum = 0.0, normA = 0.0, normB = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dotSum += a[i] * b[i];
        normA += a[i] * a[i];
        normB += b[i] * b[i];
    }
    if (normA == 0 || normB == 0) return 0.0;
    return dotSum / (std::sqrt(normA) * std::sqrt(normB));
}

void sortAndTrim(std::vector<ScoredDrama>& items, int limit) {
    std::stable_sort(items.begin(), items.end(), [](const ScoredDrama& a, const ScoredDrama& b) {
        if (a.score == b.score) return a.dramaId < b.dramaId;
        return a.score > b.score;
    });
    if (limit > 0 && static_cast<int>(items.size()) > limit) items.resize(limit);
}

std::vector<ScoredDrama> popularChannel(const FeatureSnapshot& snapshot, int limit) {
    std::vector<ScoredDrama> out;
    for (const auto& entry : snapshot.dramas) {
        out.push_back({entry.second.id, entry.second.heatPrior, "popular"});
    }
    sortAndTrim(out, limit);
    return out;
}

std::vector<ScoredDrama> genreChannel(const UserProfile& user, const FeatureSnapshot& snapshot, int limit) {
    std::vector<ScoredDrama> out;
    for (const auto& entry : snapshot.dramas) {
        double score = 0.70 * snapshot.genreAffinity(user.id, entry.second.genre) + 0.30 * entry.second.heatPrior;
        if (score <= 0) continue;
        out.push_back({entry.second.id, score, "genre"});
    }
    sortAndTrim(out, limit);
    return out;
}

std::vector<ScoredDrama> i2iChannel(const UserProfile& user, const FeatureSnapshot& snapshot, int limit) {
    std::set<std::string> seeds;
    for (const auto& id : user.longTermDramaIds) seeds.insert(id);
    for (const auto& id : user.sessionDramaIds) seeds.insert(id);
    if (seeds.empty()) return {};
    std::set<std::string> seedGenres;
    for (const auto& id : seeds) {
        const Drama* drama = snapshot.drama(id);
        if (drama != nullptr) seedGenres.insert(drama->genre);
    }
    std::vector<ScoredDrama> out;
    for (const auto& entry : snapshot.dramas) {
        if (seeds.count(entry.second.id) > 0 || seedGenres.count(entry.second.genre) == 0) continue;
        double score = 0.50 + 0.30 * entry.second.heatPrior + 0.20 * snapshot.genreAffinity(user.id, entry.second.genre);
        out.push_back({entry.second.id, score, "i2i"});
    }
    sortAndTrim(out, limit);
    return out;
}

std::vector<ScoredDrama> explorationChannel(const UserProfile& user, const FeatureSnapshot& snapshot, int limit) {
    std::vector<ScoredDrama> out;
    for (const auto& entry : snapshot.dramas) {
        if (!entry.second.isNew) continue;
        double score = 0.45 + 0.25 * (1.0 - entry.second.heatPrior) + 0.30 * snapshot.genreAffinity(user.id, entry.second.genre);
        out.push_back({entry.second.id, score, "exploration"});
    }
    sortAndTrim(out, limit);
    return out;
}

std::vector<ScoredDrama> genreFallback(const UserProfile& user, const FeatureSnapshot& snapshot, int limit) {
    std::vector<double> userVec(kGenreSpace.size() + 1, 0.0);
    bool nonzero = false;
    for (size_t i = 0; i < kGenreSpace.size(); ++i) {
        userVec[i] = snapshot.genreAffinity(user.id, kGenreSpace[i]);
        nonzero = nonzero || userVec[i] > 0;
    }
    userVec[kGenreSpace.size()] = 0.40 * user.followRate;
    nonzero = nonzero || userVec[kGenreSpace.size()] > 0;
    if (!nonzero) return {};
    std::vector<ScoredDrama> out;
    for (const auto& entry : snapshot.dramas) {
        std::vector<double> itemVec(kGenreSpace.size() + 1, 0.0);
        for (size_t i = 0; i < kGenreSpace.size(); ++i) {
            if (kGenreSpace[i] == entry.second.genre) itemVec[i] = 1.0;
        }
        itemVec[kGenreSpace.size()] = 0.40 * entry.second.heatPrior;
        double score = cosine(userVec, itemVec);
        if (score <= 0) continue;
        out.push_back({entry.second.id, score, "vector"});
    }
    sortAndTrim(out, limit);
    return out;
}

std::vector<Hit> bruteSearch(const std::vector<std::string>& ids, const std::vector<std::vector<double>>& vectors,
                             const std::vector<double>& query, int topK) {
    std::vector<double> normalized = util::normalize(query);
    std::vector<Hit> hits;
    hits.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        hits.push_back({ids[i], util::dot(normalized, vectors[i])});
    }
    std::stable_sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
        if (a.score == b.score) return a.id < b.id;
        return a.score > b.score;
    });
    if (topK > 0 && static_cast<int>(hits.size()) > topK) hits.resize(topK);
    return hits;
}

std::vector<Hit> hnswSearch(const std::vector<std::string>& ids, const std::vector<std::vector<double>>& vectors,
                            const std::vector<std::vector<int>>& graph, int efSearch,
                            const std::vector<double>& query, int topK);

}  // namespace

std::unordered_map<std::string, int> RecallResult::sizes() const {
    std::unordered_map<std::string, int> out;
    for (const auto& channel : channels) out[channel.channel] = static_cast<int>(channel.items.size());
    return out;
}

long long RecallResult::maxLatencyMs() const {
    long long maxLatency = 0;
    for (const auto& channel : channels) maxLatency = std::max(maxLatency, channel.latencyMs);
    return maxLatency;
}

IndexHolder::IndexHolder(std::string root, const ArtifactRegistry& registry)
    : root_(std::move(root)), registry_(registry) {}

void IndexHolder::reload() {
    std::string stable = registry_.version();
    slots_.clear();
    Slot stableSlot;
    if (!loadSlot(stable, stableSlot)) {
        ready_ = false;
        fallback_ = false;
        indexType_ = "genre_space";
        indexVersion_ = "none";
        detail_ = "no vector index in artifact " + stable;
        dimension_ = 0;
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
    indexType_ = stableSlot.indexType;
    indexVersion_ = stableSlot.indexVersion;
    dimension_ = stableSlot.dimension;
    detail_ = "loaded vector index versions=" + std::to_string(slots_.size());
}

bool IndexHolder::userVector(const std::string& userId, const std::string& version, std::vector<double>& out) const {
    const Slot* slot = slotFor(version);
    if (slot == nullptr) return false;
    auto it = slot->userVectors.find(userId);
    if (it == slot->userVectors.end()) return false;
    out = it->second;
    return true;
}

bool IndexHolder::meanItemVectors(const std::vector<std::string>& dramaIds, const std::string& version,
                                  std::vector<double>& out) const {
    const Slot* slot = slotFor(version);
    if (slot == nullptr) return false;
    std::vector<double> acc;
    int count = 0;
    for (const auto& id : dramaIds) {
        auto it = slot->itemVectors.find(id);
        if (it == slot->itemVectors.end()) continue;
        if (acc.empty()) acc.assign(it->second.size(), 0.0);
        if (acc.size() != it->second.size()) continue;
        for (size_t i = 0; i < acc.size(); ++i) acc[i] += it->second[i];
        ++count;
    }
    if (acc.empty() || count == 0) return false;
    for (double& value : acc) value /= static_cast<double>(count);
    out = util::normalize(acc);
    return true;
}

std::vector<ScoredDrama> IndexHolder::search(const std::vector<double>& query, int topK,
                                             const std::string& version, const std::string& channel) const {
    const Slot* slot = slotFor(version);
    if (slot == nullptr || static_cast<int>(query.size()) != slot->dimension || topK <= 0) return {};
    std::vector<Hit> hits = hnswSearch(slot->ids, slot->vectors, slot->graph, slot->efSearch, query, topK);
    std::vector<ScoredDrama> out;
    for (const auto& hit : hits) {
        if (slot->dropNonPositive() && hit.score <= 0) continue;
        out.push_back({hit.id, hit.score, channel});
    }
    return out;
}

bool IndexHolder::loadSlot(const std::string& version, Slot& out) const {
    if (version.empty() || version == "mock-0.1.0") return false;
    namespace fs = std::filesystem;
    std::string dir = root_ + "/" + version;
    std::string vectorSource = "genre_onehot";
    if (fs::exists(dir + "/index_manifest.json")) {
        try {
            json::Value manifest = json::parse(readFile(dir + "/index_manifest.json"));
            if (!manifest.get("vector_source").asString().empty()) {
                vectorSource = manifest.get("vector_source").asString();
            }
        } catch (...) {
        }
    }
    std::unordered_map<std::string, std::vector<double>> userVectors;
    std::string usersRaw = readFile(dir + "/user_vectors.json");
    if (!usersRaw.empty()) {
        try {
            json::Value users = json::parse(usersRaw);
            for (const auto& entry : users.entries()) {
                std::vector<double> vec;
                for (const auto& item : entry.second.items()) vec.push_back(item.asDouble());
                userVectors[entry.first] = util::normalize(vec);
            }
        } catch (...) {
        }
    }
    std::string hnswRaw = readFile(dir + "/hnsw_index.json");
    if (!hnswRaw.empty()) {
        try {
            json::Value node = json::parse(hnswRaw);
            if (node.get("format").asString() == "hnsw_v1") {
                out.indexType = node.get("index_type").asString("hnsw");
                out.indexVersion = node.get("index_version").asString();
                out.dimension = node.get("dimension").asInt();
                out.efSearch = std::max(1, node.get("ef_search").asInt(32));
                for (const auto& idNode : node.get("ids").items()) out.ids.push_back(idNode.asString());
                for (const auto& vecNode : node.get("vectors").items()) {
                    std::vector<double> vec;
                    for (const auto& value : vecNode.items()) vec.push_back(value.asDouble());
                    out.vectors.push_back(vec);
                }
                for (const auto& graphNode : node.get("graph").items()) {
                    std::vector<int> neighbors;
                    for (const auto& value : graphNode.items()) neighbors.push_back(value.asInt());
                    out.graph.push_back(neighbors);
                }
                out.vectorSource = vectorSource;
                out.userVectors = userVectors;
                for (size_t i = 0; i < out.ids.size() && i < out.vectors.size(); ++i) {
                    out.itemVectors[out.ids[i]] = out.vectors[i];
                }
                return true;
            }
        } catch (...) {
        }
    }
    std::string itemRaw = readFile(dir + "/item_vectors.json");
    if (!itemRaw.empty()) {
        try {
            json::Value node = json::parse(itemRaw);
            out.indexType = "brute";
            out.indexVersion = "local-brute-" + version;
            out.vectorSource = vectorSource;
            out.userVectors = userVectors;
            std::vector<std::string> ids;
            for (const auto& entry : node.entries()) {
                std::vector<double> vec;
                for (const auto& value : entry.second.items()) vec.push_back(value.asDouble());
                out.itemVectors[entry.first] = vec;
                ids.push_back(entry.first);
            }
            std::sort(ids.begin(), ids.end());
            for (const auto& id : ids) {
                out.ids.push_back(id);
                out.vectors.push_back(out.itemVectors[id]);
            }
            out.dimension = out.vectors.empty() ? 0 : static_cast<int>(out.vectors[0].size());
            return true;
        } catch (...) {
        }
    }
    return false;
}

const IndexHolder::Slot* IndexHolder::slotFor(const std::string& version) const {
    auto it = slots_.find(version);
    if (it != slots_.end()) return &it->second;
    it = slots_.find(activeVersion_);
    return it == slots_.end() ? nullptr : &it->second;
}

GenerativeClient::GenerativeClient(std::string root, const ArtifactRegistry& registry)
    : root_(std::move(root)), registry_(registry) {}

void GenerativeClient::reload() {
    std::string stable = registry_.version();
    slots_.clear();
    Slot stableSlot;
    if (!loadSlot(stable, stableSlot)) {
        ready_ = false;
        source_ = "missing";
        version_ = "none";
        dramaCount_ = 0;
        detail_ = "generative index missing in artifact " + stable;
        return;
    }
    slots_[stable] = stableSlot;
    activeVersion_ = stable;
    if (!registry_.canaryVersion().empty() && registry_.canaryVersion() != stable) {
        Slot canarySlot;
        if (loadSlot(registry_.canaryVersion(), canarySlot)) slots_[registry_.canaryVersion()] = canarySlot;
    }
    ready_ = true;
    source_ = stableSlot.source;
    version_ = stableSlot.version;
    dramaCount_ = static_cast<int>(stableSlot.embeddings.size());
    detail_ = "loaded generative index versions=" + std::to_string(slots_.size());
}

std::vector<ScoredDrama> GenerativeClient::recall(const UserProfile& user, const FeatureSnapshot& snapshot,
                                                  int limit, const std::string& version) const {
    const Slot* slot = slotFor(version);
    if (!ready_ || limit <= 0 || slot == nullptr) return {};
    std::vector<double> acc;
    int count = 0;
    for (const auto& id : historyIds(user)) {
        auto it = slot->embeddings.find(id);
        if (it == slot->embeddings.end()) continue;
        if (acc.empty()) acc.assign(it->second.size(), 0.0);
        if (acc.size() != it->second.size()) continue;
        for (size_t i = 0; i < acc.size(); ++i) acc[i] += it->second[i];
        ++count;
    }
    if (acc.empty() || count == 0) return {};
    for (double& value : acc) value /= static_cast<double>(count);
    std::vector<double> query = util::normalize(acc);

    std::vector<ScoredDrama> out;
    for (const auto& entry : slot->embeddings) {
        if (snapshot.drama(entry.first) == nullptr) continue;
        double score = util::dot(query, entry.second);
        if (score <= 0) continue;
        out.push_back({entry.first, score, "generative"});
    }
    sortAndTrim(out, limit);
    return out;
}

bool GenerativeClient::loadSlot(const std::string& version, Slot& out) const {
    if (version.empty() || version == "mock-0.1.0") return false;
    std::string dir = root_ + "/" + version;
    std::string manifestRaw = readFile(dir + "/generative_manifest.json");
    std::string embeddingsRaw = readFile(dir + "/title_embeddings.json");
    if (manifestRaw.empty() || embeddingsRaw.empty()) return false;
    try {
        json::Value manifest = json::parse(manifestRaw);
        json::Value embeddings = json::parse(embeddingsRaw);
        out.source = manifest.get("embedding_source").asString("local_hash");
        out.version = manifest.get("version").asString("unknown");
        out.dimension = manifest.get("dimension").asInt(64);
        for (const auto& entry : embeddings.entries()) {
            std::vector<double> vec;
            for (const auto& value : entry.second.items()) vec.push_back(value.asDouble());
            out.embeddings[entry.first] = vec;
        }
    } catch (...) {
        return false;
    }
    if (out.dimension <= 0) out.dimension = 64;
    return true;
}

const GenerativeClient::Slot* GenerativeClient::slotFor(const std::string& version) const {
    auto it = slots_.find(version);
    if (it != slots_.end()) return &it->second;
    it = slots_.find(activeVersion_);
    return it == slots_.end() ? nullptr : &it->second;
}

RecallOrchestrator::RecallOrchestrator(const IndexHolder& holder, const GenerativeClient& generative,
                                       int defaultQuota, int recallTimeoutMs)
    : holder_(holder), generative_(generative), defaultQuota_(defaultQuota), recallTimeoutMs_(recallTimeoutMs) {}

namespace {

std::vector<Hit> hnswSearch(const std::vector<std::string>& ids, const std::vector<std::vector<double>>& vectors,
                            const std::vector<std::vector<int>>& graph, int efSearch,
                            const std::vector<double>& query, int topK) {
    if (ids.empty() || topK <= 0) return {};
    bool hasEdges = false;
    for (const auto& neighbors : graph) {
        if (!neighbors.empty()) {
            hasEdges = true;
            break;
        }
    }
    if (!hasEdges) return bruteSearch(ids, vectors, query, topK);

    std::vector<double> normalized = util::normalize(query);
    size_t best = static_cast<size_t>(
        util::javaFloorMod(static_cast<int32_t>(util::javaHash(ids[0])), static_cast<uint32_t>(ids.size())));
    double bestScore = util::dot(normalized, vectors[best]);
    std::set<size_t> visited{best};
    bool improved = true;
    while (improved) {
        improved = false;
        if (best >= graph.size()) break;
        for (int neighbor : graph[best]) {
            size_t index = static_cast<size_t>(neighbor);
            if (index >= vectors.size() || visited.count(index) > 0) continue;
            visited.insert(index);
            double score = util::dot(normalized, vectors[index]);
            if (score > bestScore) {
                bestScore = score;
                best = index;
                improved = true;
            }
        }
    }

    struct Node {
        size_t index;
        double score;
    };
    std::vector<Node> explore{{best, bestScore}};
    std::vector<Node> top;
    std::set<size_t> seen{best};
    auto pushTop = [&](const Node& node) {
        top.push_back(node);
        std::stable_sort(top.begin(), top.end(), [](const Node& a, const Node& b) { return a.score < b.score; });
        while (static_cast<int>(top.size()) > efSearch) top.erase(top.begin());
    };
    while (!explore.empty()) {
        Node current = explore.front();
        explore.erase(explore.begin());
        if (static_cast<int>(top.size()) >= efSearch && current.score < top.front().score) break;
        pushTop(current);
        if (current.index >= graph.size()) continue;
        for (int neighbor : graph[current.index]) {
            size_t index = static_cast<size_t>(neighbor);
            if (index >= vectors.size() || seen.count(index) > 0) continue;
            seen.insert(index);
            double score = util::dot(normalized, vectors[index]);
            Node node{static_cast<size_t>(index), score};
            if (static_cast<int>(top.size()) < efSearch || score > top.front().score) {
                explore.push_back(node);
                pushTop(node);
            }
        }
    }
    std::vector<Hit> hits;
    hits.reserve(top.size());
    for (const auto& node : top) hits.push_back({ids[node.index], node.score});
    std::stable_sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
        if (a.score == b.score) return a.id < b.id;
        return a.score > b.score;
    });
    if (static_cast<int>(hits.size()) > topK) hits.resize(topK);
    return hits;
}

}  // namespace

RecallResult RecallOrchestrator::recall(const UserProfile& user, const FeatureSnapshot& snapshot,
                                        const std::unordered_map<std::string, int>& quotas,
                                        const std::string& requestChannel, const std::string& version) const {
    (void)requestChannel;
    RecallResult result;
    auto quotaOf = [&](const char* name) {
        auto it = quotas.find(name);
        if (it == quotas.end() || it->second <= 0) return defaultQuota_;
        return it->second;
    };

    struct ChannelSpec {
        std::string name;
        std::function<std::vector<ScoredDrama>()> run;
    };
    std::vector<ChannelSpec> specs;
    specs.push_back({"popular", [&]() { return popularChannel(snapshot, quotaOf("popular")); }});
    specs.push_back({"genre", [&]() { return genreChannel(user, snapshot, quotaOf("genre")); }});
    specs.push_back({"i2i", [&]() { return i2iChannel(user, snapshot, quotaOf("i2i")); }});
    specs.push_back({"exploration", [&]() { return explorationChannel(user, snapshot, quotaOf("exploration")); }});
    specs.push_back({"vector", [&]() -> std::vector<ScoredDrama> {
                         if (!holder_.ready()) return genreFallback(user, snapshot, quotaOf("vector"));
                         std::vector<double> query;
                         if (!holder_.userVector(user.id, version, query)) {
                             if (!holder_.meanItemVectors(historyIds(user), version, query)) {
                                 if (holder_.dimension() == static_cast<int>(kGenreSpace.size()) + 1) {
                                     return genreFallback(user, snapshot, quotaOf("vector"));
                                 }
                                 return std::vector<ScoredDrama>{};
                             }
                         }
                         std::vector<ScoredDrama> hits = holder_.search(query, quotaOf("vector"), version, "vector");
                         if (!hits.empty()) return hits;
                         if (holder_.dimension() == static_cast<int>(kGenreSpace.size()) + 1) {
                             return genreFallback(user, snapshot, quotaOf("vector"));
                         }
                         return std::vector<ScoredDrama>{};
                     }});
    specs.push_back({"generative", [&]() {
                         return generative_.recall(user, snapshot, quotaOf("generative"), version);
                     }});

    std::vector<std::future<std::pair<long long, std::vector<ScoredDrama>>>> futures;
    std::vector<std::string> names;
    for (size_t i = 0; i < specs.size(); ++i) {
        ChannelSpec spec = specs[i];
        long long start = util::nowMillis();
        futures.push_back(std::async(std::launch::async, [spec, start]() {
            std::vector<ScoredDrama> items = spec.run();
            return std::make_pair(util::nowMillis() - start, std::move(items));
        }));
        names.push_back(spec.name);
    }
    for (size_t i = 0; i < futures.size(); ++i) {
        if (futures[i].wait_for(std::chrono::milliseconds(recallTimeoutMs_)) != std::future_status::ready) {
            result.degradeReasons.push_back("recall_timeout:" + names[i]);
            continue;
        }
        auto outcome = futures[i].get();
        result.channels.push_back(ChannelResult{names[i], std::move(outcome.second), outcome.first});
    }
    return result;
}

RecallResult RecallOrchestrator::popularFallback(const UserProfile& user, const FeatureSnapshot& snapshot,
                                                 int limit, const std::string&) const {
    (void)user;
    long long start = util::nowMillis();
    std::vector<ScoredDrama> items = popularChannel(snapshot, limit);
    RecallResult result;
    result.channels.push_back(ChannelResult{"popular_fallback", std::move(items), util::nowMillis() - start});
    result.degradeReasons.push_back("fallback_popular");
    return result;
}

}  // namespace rec
