#include "rec/feature.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace rec {
namespace {

std::vector<std::string> splitCsvLine(const std::string& line) {
    std::vector<std::string> cells;
    std::string cell;
    bool inQuotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '"') {
            if (inQuotes && i + 1 < line.size() && line[i + 1] == '"') {
                cell += '"';
                ++i;
            } else {
                inQuotes = !inQuotes;
            }
            continue;
        }
        if (c == ',' && !inQuotes) {
            cells.push_back(cell);
            cell.clear();
            continue;
        }
        cell += c;
    }
    cells.push_back(cell);
    return cells;
}

std::vector<std::unordered_map<std::string, std::string>> readCsv(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("missing csv: " + path);
    std::string line;
    std::vector<std::unordered_map<std::string, std::string>> rows;
    std::vector<std::string> header;
    bool first = true;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::vector<std::string> cells = splitCsvLine(line);
        if (first) {
            header = cells;
            first = false;
            continue;
        }
        std::unordered_map<std::string, std::string> row;
        for (size_t i = 0; i < header.size() && i < cells.size(); ++i) {
            row[header[i]] = cells[i];
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

std::string cell(const std::unordered_map<std::string, std::string>& row, const std::string& key) {
    auto it = row.find(key);
    return it == row.end() ? std::string() : it->second;
}

int toInt(const std::string& value) {
    try {
        return std::stoi(util::trim(value));
    } catch (...) {
        return 0;
    }
}

long long toLong(const std::string& value) {
    try {
        return std::stoll(util::trim(value));
    } catch (...) {
        return 0;
    }
}

double toDouble(const std::string& value) {
    try {
        return std::stod(util::trim(value));
    } catch (...) {
        return 0.0;
    }
}

std::vector<std::string> toList(const std::string& value) {
    std::vector<std::string> out;
    for (const auto& part : util::split(value, '|')) {
        std::string trimmed = util::trim(part);
        if (!trimmed.empty()) out.push_back(trimmed);
    }
    return out;
}

FeatureSnapshot loadSnapshot(const std::string& dataDir) {
    FeatureSnapshot snapshot;

    for (const auto& row : readCsv(dataDir + "/users.csv")) {
        UserProfile user;
        user.id = cell(row, "user_id");
        user.gender = cell(row, "gender");
        user.ageBucket = cell(row, "age_bucket");
        user.cityLevel = cell(row, "city_level");
        user.declaredGenres = toList(cell(row, "declared_genres"));
        user.newsInterestTags = toList(cell(row, "news_interest_tags"));
        user.activeDays1 = toInt(cell(row, "active_days_1d"));
        user.activeDays7 = toInt(cell(row, "active_days_7d"));
        user.activeDays30 = toInt(cell(row, "active_days_30d"));
        user.followRate = toDouble(cell(row, "follow_rate"));
        user.longTermDramaIds = toList(cell(row, "long_term_drama_ids"));
        user.sessionDramaIds = toList(cell(row, "session_drama_ids"));
        snapshot.users[user.id] = user;
    }

    for (const auto& row : readCsv(dataDir + "/dramas.csv")) {
        Drama drama;
        drama.id = cell(row, "drama_id");
        drama.title = cell(row, "title");
        drama.genre = cell(row, "genre");
        drama.seriesStatus = cell(row, "series_status");
        drama.onlineTime = cell(row, "online_time");
        drama.heatPrior = toDouble(cell(row, "heat_prior"));
        drama.episodeCount = toInt(cell(row, "episode_count"));
        drama.isNew = toInt(cell(row, "is_new")) == 1;
        snapshot.dramas[drama.id] = drama;
    }

    for (const auto& row : readCsv(dataDir + "/episodes.csv")) {
        Episode episode;
        episode.id = cell(row, "episode_id");
        episode.dramaId = cell(row, "drama_id");
        episode.epNo = toInt(cell(row, "ep_no"));
        episode.durationMs = toLong(cell(row, "duration_ms"));
        episode.title = cell(row, "title");
        snapshot.episodesByDrama[episode.dramaId].push_back(episode);
    }
    for (auto& entry : snapshot.episodesByDrama) {
        std::sort(entry.second.begin(), entry.second.end(),
                  [](const Episode& a, const Episode& b) { return a.epNo < b.epNo; });
    }

    for (const auto& row : readCsv(dataDir + "/history.csv")) {
        std::string userId = cell(row, "user_id");
        std::string dramaId = cell(row, "drama_id");
        int progress = toInt(cell(row, "progress_ep"));
        int& current = snapshot.progressByUser[userId][dramaId];
        current = std::max(current, progress);
    }

    for (const auto& entry : snapshot.users) {
        const UserProfile& user = entry.second;
        std::unordered_map<std::string, double> weights;
        for (const auto& genre : user.declaredGenres) weights[genre] += 1.0;
        for (const auto& dramaId : user.longTermDramaIds) {
            const Drama* drama = snapshot.drama(dramaId);
            if (drama != nullptr) weights[drama->genre] += 0.55;
        }
        for (const auto& dramaId : user.sessionDramaIds) {
            const Drama* drama = snapshot.drama(dramaId);
            if (drama != nullptr) weights[drama->genre] += 0.8;
        }
        auto progressIt = snapshot.progressByUser.find(user.id);
        if (progressIt != snapshot.progressByUser.end()) {
            for (const auto& progressEntry : progressIt->second) {
                const Drama* drama = snapshot.drama(progressEntry.first);
                if (drama != nullptr) weights[drama->genre] += 0.25;
            }
        }
        double maxWeight = 1.0;
        for (const auto& weight : weights) maxWeight = std::max(maxWeight, weight.second);
        for (auto& weight : weights) weight.second = std::min(1.0, weight.second / maxWeight);
        snapshot.genreAffinityByUser[user.id] = std::move(weights);
    }

    snapshot.loadedAt = util::nowIso();
    return snapshot;
}

}  // namespace

FeatureCache::FeatureCache(size_t capacity) : capacity_(std::max<size_t>(16, capacity)) {}

void FeatureCache::put(const std::string& key, const json::Value& value) {
    auto it = index_.find(key);
    if (it != index_.end()) {
        it->second->second = value;
        order_.splice(order_.begin(), order_, it->second);
        return;
    }
    order_.emplace_front(key, value);
    index_[key] = order_.begin();
    while (order_.size() > capacity_) {
        index_.erase(order_.back().first);
        order_.pop_back();
    }
}

bool FeatureCache::get(const std::string& key, json::Value& out) {
    auto it = index_.find(key);
    if (it == index_.end()) return false;
    out = it->second->second;
    order_.splice(order_.begin(), order_, it->second);
    return true;
}

void FeatureCache::clear() {
    order_.clear();
    index_.clear();
}

size_t FeatureCache::size() { return order_.size(); }

LocalFeatureStore::LocalFeatureStore(std::string dataDir) : dataDir_(std::move(dataDir)) {}

void LocalFeatureStore::reload() { snapshot_ = loadSnapshot(dataDir_); }

ArtifactFeatureStore::ArtifactFeatureStore(std::string root, FeatureCache& cache, const ArtifactRegistry& registry)
    : root_(std::move(root)), cache_(cache), registry_(registry) {}

void ArtifactFeatureStore::reload() {
    cache_.clear();
    std::string stable = registry_.version();
    Slot stableSlot;
    if (!loadSlot(stable, stableSlot)) {
        ready_ = false;
        fallback_ = false;
        source_ = "missing";
        featureVersion_ = "none";
        asOf_.clear();
        detail_ = "feature_store.json unavailable for " + stable;
        slots_.clear();
        return;
    }
    slots_.clear();
    slots_[stable] = stableSlot;
    if (!registry_.canaryVersion().empty() && registry_.canaryVersion() != stable) {
        Slot canarySlot;
        if (loadSlot(registry_.canaryVersion(), canarySlot)) {
            slots_[registry_.canaryVersion()] = canarySlot;
        }
    }
    ready_ = true;
    fallback_ = false;
    source_ = "artifact";
    activeVersion_ = stable;
    featureVersion_ = stableSlot.featureVersion;
    asOf_ = stableSlot.asOf;
    detail_ = "loaded feature_store versions=" + std::to_string(slots_.size());
}

bool ArtifactFeatureStore::dramaStat(const std::string& dramaId, const std::string& version, DramaStat& out) {
    const Slot* slot = slotFor(version);
    if (slot == nullptr) return false;
    std::string key = "drama_stats:" + version + ":" + dramaId;
    json::Value cached;
    if (cache_.get(key, cached)) {
        DramaStat stat;
        stat.onlineDays = cached.get("online_days").asInt();
        stat.ctr = cached.get("ctr").asDouble();
        stat.finishRate = cached.get("finish_rate").asDouble();
        out = stat;
        return true;
    }
    auto it = slot->dramas.find(dramaId);
    if (it == slot->dramas.end()) return false;
    json::Value encoded = json::Value::objectValue();
    encoded.set("online_days", json::Value::of(it->second.onlineDays));
    encoded.set("ctr", json::Value::of(it->second.ctr));
    encoded.set("finish_rate", json::Value::of(it->second.finishRate));
    cache_.put(key, encoded);
    out = it->second;
    return true;
}

bool ArtifactFeatureStore::recentFinish(const std::string& userId, const std::string& version, int& out) {
    const Slot* slot = slotFor(version);
    if (slot == nullptr) return false;
    std::string key = "user_stats:" + version + ":" + userId;
    json::Value cached;
    if (cache_.get(key, cached)) {
        out = cached.asInt();
        return true;
    }
    auto it = slot->users.find(userId);
    if (it == slot->users.end()) return false;
    cache_.put(key, json::Value::of(it->second));
    out = it->second;
    return true;
}

const ArtifactFeatureStore::Slot* ArtifactFeatureStore::slotFor(const std::string& version) const {
    if (!ready_) return nullptr;
    auto it = slots_.find(version);
    if (it != slots_.end()) return &it->second;
    it = slots_.find(activeVersion_);
    return it == slots_.end() ? nullptr : &it->second;
}

bool ArtifactFeatureStore::loadSlot(const std::string& version, Slot& out) {
    if (version.empty()) return false;
    std::ifstream file(root_ + "/" + version + "/feature_store.json");
    if (!file) return false;
    std::stringstream buffer;
    buffer << file.rdbuf();
    json::Value node;
    try {
        node = json::parse(buffer.str());
    } catch (...) {
        return false;
    }
    if (node.get("format").asString() != "feature_store_v1") return false;
    out.featureVersion = node.get("feature_version").asString("unknown");
    out.asOf = node.get("as_of").asString();
    for (const auto& entry : node.get("dramas").entries()) {
        DramaStat stat;
        stat.onlineDays = entry.second.get("online_days").asInt();
        stat.ctr = entry.second.get("ctr").asDouble();
        stat.finishRate = entry.second.get("finish_rate").asDouble();
        out.dramas[entry.first] = stat;
    }
    for (const auto& entry : node.get("users").entries()) {
        out.users[entry.first] = entry.second.get("recent_finish_cnt").asInt();
    }
    return true;
}

}  // namespace rec
