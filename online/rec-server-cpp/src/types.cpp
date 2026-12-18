#include "rec/types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <random>
#include <sstream>

#include "rec/yamlmini.hpp"

namespace rec {

UserProfile UserProfile::anonymous(const std::string& userId) {
    UserProfile user;
    user.id = userId;
    user.gender = "U";
    user.ageBucket = "unknown";
    user.cityLevel = "unknown";
    return user;
}

UserProfile FeatureSnapshot::userOrAnonymous(const std::string& userId) const {
    auto it = users.find(userId);
    if (it != users.end()) return it->second;
    return UserProfile::anonymous(userId);
}

bool FeatureSnapshot::hasUser(const std::string& userId) const { return users.count(userId) > 0; }

const Drama* FeatureSnapshot::drama(const std::string& dramaId) const {
    auto it = dramas.find(dramaId);
    return it == dramas.end() ? nullptr : &it->second;
}

const std::vector<Episode>* FeatureSnapshot::episodesOf(const std::string& dramaId) const {
    auto it = episodesByDrama.find(dramaId);
    return it == episodesByDrama.end() ? nullptr : &it->second;
}

int FeatureSnapshot::progress(const std::string& userId, const std::string& dramaId) const {
    auto user = progressByUser.find(userId);
    if (user == progressByUser.end()) return 0;
    auto entry = user->second.find(dramaId);
    return entry == user->second.end() ? 0 : entry->second;
}

bool FeatureSnapshot::nextEpisode(const std::string& userId, const std::string& dramaId, Episode& out) const {
    const auto* episodes = episodesOf(dramaId);
    if (episodes == nullptr || episodes->empty()) return false;
    int next = progress(userId, dramaId) + 1;
    if (next > static_cast<int>(episodes->size())) return false;
    out = (*episodes)[next - 1];
    return true;
}

double FeatureSnapshot::genreAffinity(const std::string& userId, const std::string& genre) const {
    auto user = genreAffinityByUser.find(userId);
    if (user == genreAffinityByUser.end()) return 0.0;
    auto entry = user->second.find(genre);
    return entry == user->second.end() ? 0.0 : entry->second;
}

int FeatureSnapshot::progressSize(const std::string& userId) const {
    auto it = progressByUser.find(userId);
    return it == progressByUser.end() ? 0 : static_cast<int>(it->second.size());
}

int FeatureSnapshot::episodeCount() const {
    int total = 0;
    for (const auto& entry : episodesByDrama) total += static_cast<int>(entry.second.size());
    return total;
}

namespace util {

uint64_t fnv1a(const std::string& value) {
    uint64_t hash = 1469598103934665603ULL;
    for (unsigned char c : value) {
        hash ^= static_cast<uint64_t>(c);
        hash *= 1099511628211ULL;
    }
    return hash;
}

uint32_t javaHash(const std::string& value) {
    int32_t hash = 0;
    size_t i = 0;
    while (i < value.size()) {
        unsigned char lead = static_cast<unsigned char>(value[i]);
        uint32_t code = 0;
        size_t extra = 0;
        if (lead < 0x80) { code = lead; extra = 0; }
        else if ((lead & 0xE0) == 0xC0) { code = lead & 0x1F; extra = 1; }
        else if ((lead & 0xF0) == 0xE0) { code = lead & 0x0F; extra = 2; }
        else if ((lead & 0xF8) == 0xF0) { code = lead & 0x07; extra = 3; }
        else { code = lead; extra = 0; }
        for (size_t k = 1; k <= extra && i + k < value.size(); ++k) {
            code = (code << 6) | (static_cast<unsigned char>(value[i + k]) & 0x3F);
        }
        i += extra + 1;
        if (code <= 0xFFFF) {
            hash = static_cast<int32_t>(31 * static_cast<uint32_t>(hash) + code);
        } else {
            uint32_t v = code - 0x10000;
            uint32_t high = 0xD800 + (v >> 10);
            uint32_t low = 0xDC00 + (v & 0x3FF);
            hash = static_cast<int32_t>(31 * static_cast<uint32_t>(hash) + high);
            hash = static_cast<int32_t>(31 * static_cast<uint32_t>(hash) + low);
        }
    }
    return static_cast<uint32_t>(hash);
}

uint32_t javaFloorMod(int32_t value, uint32_t mod) {
    int32_t rem = value % static_cast<int32_t>(mod);
    if (rem < 0) rem += static_cast<int32_t>(mod);
    return static_cast<uint32_t>(rem);
}

std::vector<std::string> split(const std::string& value, char delimiter) {
    std::vector<std::string> out;
    std::string item;
    std::istringstream stream(value);
    while (std::getline(stream, item, delimiter)) {
        out.push_back(item);
    }
    return out;
}

std::string trim(const std::string& value) {
    size_t start = 0;
    size_t end = value.size();
    while (start < end && (value[start] == ' ' || value[start] == '\t' || value[start] == '\r' || value[start] == '\n')) ++start;
    while (end > start && (value[end - 1] == ' ' || value[end - 1] == '\t' || value[end - 1] == '\r' || value[end - 1] == '\n')) --end;
    return value.substr(start, end - start);
}

std::vector<double> normalize(const std::vector<double>& vec) {
    double norm = 0.0;
    for (double value : vec) norm += value * value;
    if (norm <= 0.0) return std::vector<double>(vec.size(), 0.0);
    double scale = 1.0 / std::sqrt(norm);
    std::vector<double> out(vec.size());
    for (size_t i = 0; i < vec.size(); ++i) out[i] = vec[i] * scale;
    return out;
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    size_t n = std::min(a.size(), b.size());
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

std::string nowIso() {
    auto now = std::chrono::system_clock::now();
    std::time_t seconds = std::chrono::system_clock::to_time_t(now);
    std::tm tmUtc{};
    gmtime_r(&seconds, &tmUtc);
    char buffer[32];
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &tmUtc);
    return std::string(buffer);
}

long long nowMillis() {
    auto now = std::chrono::system_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
}

std::string randomHex(size_t bytes) {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    static const char* digits = "0123456789abcdef";
    std::string out;
    out.reserve(bytes * 2);
    for (size_t i = 0; i < bytes; ++i) {
        uint64_t value = rng() & 0xFF;
        out += digits[(value >> 4) & 0xF];
        out += digits[value & 0xF];
    }
    return out;
}

}  // namespace util
}  // namespace rec

namespace rec {
namespace {

std::string expandPlaceholders(const std::string& value) {
    std::string result = value;
    while (true) {
        size_t start = result.find("${");
        if (start == std::string::npos) return result;
        size_t end = result.find('}', start);
        if (end == std::string::npos) return result;
        std::string inner = result.substr(start + 2, end - start - 2);
        std::string name = inner;
        std::string fallback;
        size_t colon = inner.find(':');
        if (colon != std::string::npos) {
            name = inner.substr(0, colon);
            fallback = inner.substr(colon + 1);
        }
        const char* env = std::getenv(name.c_str());
        std::string replacement = (env != nullptr && *env != '\0') ? std::string(env) : fallback;
        result = result.substr(0, start) + replacement + result.substr(end + 1);
    }
}

std::string readEnv(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr ? std::string() : std::string(value);
}

}  // namespace

Config Config::load(const std::string& path) {
    Config config;
    try {
        json::Value root = yamlmini::parseFile(path);
        std::string port = expandPlaceholders(root.get("server").get("port").asString());
        if (!port.empty()) config.addr = ":" + port;
        const json::Value& rec = root.get("rec");
        std::string dataDir = expandPlaceholders(rec.get("data-dir").asString());
        if (!dataDir.empty()) config.dataDir = dataDir;
        std::string artifactsDir = expandPlaceholders(rec.get("artifacts-dir").asString());
        if (!artifactsDir.empty()) config.artifactsDir = artifactsDir;
        std::string experimentConfig = expandPlaceholders(rec.get("experiment-config").asString());
        if (!experimentConfig.empty()) config.experimentConfig = experimentConfig;
        std::string adminToken = expandPlaceholders(rec.get("admin-token").asString());
        if (!adminToken.empty()) config.adminToken = adminToken;
        if (rec.get("total-timeout-ms").asInt() > 0) config.totalTimeoutMs = rec.get("total-timeout-ms").asInt();
        if (rec.get("recall-timeout-ms").asInt() > 0) config.recallTimeoutMs = rec.get("recall-timeout-ms").asInt();
        if (rec.get("recall-threads").asInt() > 0) config.recallThreads = rec.get("recall-threads").asInt();
        if (rec.get("default-recall-quota").asInt() > 0) config.defaultRecallQuota = rec.get("default-recall-quota").asInt();
        if (rec.get("prerank-limit").asInt() > 0) config.prerankLimit = rec.get("prerank-limit").asInt();
        if (rec.get("rank-limit").asInt() > 0) config.rankLimit = rec.get("rank-limit").asInt();
        if (rec.get("default-page-size").asInt() > 0) config.defaultPageSize = rec.get("default-page-size").asInt();
        if (rec.get("max-per-genre").asInt() > 0) config.maxPerGenre = rec.get("max-per-genre").asInt();
        if (rec.get("max-new-drama-slots").asInt() > 0) config.maxNewDramaSlots = rec.get("max-new-drama-slots").asInt();
        if (rec.get("blacklist-dramas").isArray() && rec.get("blacklist-dramas").size() > 0) {
            config.blacklistDramas.clear();
            for (const auto& item : rec.get("blacklist-dramas").items()) {
                config.blacklistDramas.push_back(item.asString());
            }
        }
    } catch (...) {
    }
    std::string port = readEnv("SERVER_PORT");
    if (!port.empty()) config.addr = ":" + port;
    std::string envValue;
    if (!(envValue = readEnv("REC_DATA_DIR")).empty()) config.dataDir = envValue;
    if (!(envValue = readEnv("REC_ARTIFACTS_DIR")).empty()) config.artifactsDir = envValue;
    if (!(envValue = readEnv("REC_EXPERIMENT_CONFIG")).empty()) config.experimentConfig = envValue;
    if (!(envValue = readEnv("REC_ADMIN_TOKEN")).empty()) config.adminToken = envValue;
    if (!(envValue = readEnv("REC_TOTAL_TIMEOUT_MS")).empty()) {
        try { config.totalTimeoutMs = std::stoi(envValue); } catch (...) {}
    }
    if (!(envValue = readEnv("REC_RECALL_TIMEOUT_MS")).empty()) {
        try { config.recallTimeoutMs = std::stoi(envValue); } catch (...) {}
    }
    return config;
}

}  // namespace rec
