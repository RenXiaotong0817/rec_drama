#include "rec/artifact.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "rec/types.hpp"

namespace rec {
namespace {

std::string readText(const std::string& path) {
    std::ifstream file(path);
    if (!file) return {};
    std::stringstream buffer;
    buffer << file.rdbuf();
    return util::trim(buffer.str());
}

bool isDirectory(const std::string& path) {
    std::error_code ec;
    return std::filesystem::is_directory(path, ec);
}

json::Value readJson(const std::string& path) {
    std::ifstream file(path);
    if (!file) return json::Value::objectValue();
    std::stringstream buffer;
    buffer << file.rdbuf();
    try {
        return json::parse(buffer.str());
    } catch (...) {
        return json::Value::objectValue();
    }
}

}  // namespace

ArtifactRegistry::ArtifactRegistry(std::string root, VersionSink* sink)
    : root_(std::move(root)), sink_(sink) {}

void ArtifactRegistry::reload() {
    std::string currentPath = root_ + "/current";
    std::string version = readText(currentPath);
    if (version.empty()) {
        canaryVersion_.clear();
        canaryTraffic_ = 0;
        if (sink_ != nullptr) sink_->setArtifactVersions(modelVersion_, "");
        return;
    }
    manifest_ = readJson(root_ + "/" + version + "/manifest.json");
    std::string index = manifest_.get("index_version").asString("local-index");
    modelVersion_ = version;
    indexVersion_ = index;

    std::string canary = readText(root_ + "/canary");
    std::string trafficRaw = readText(root_ + "/canary_traffic");
    int traffic = 0;
    if (!trafficRaw.empty()) {
        try {
            traffic = std::stoi(trafficRaw);
        } catch (...) {
            traffic = 0;
        }
    }
    if (canary.empty() || traffic <= 0 || !isDirectory(root_ + "/" + canary)) {
        canaryVersion_.clear();
        canaryTraffic_ = 0;
    } else {
        canaryTraffic_ = std::min(100, traffic);
        canaryVersion_ = canary;
    }
    if (sink_ != nullptr) sink_->setArtifactVersions(modelVersion_, canaryVersion_);
}

Assignment ArtifactRegistry::assign(const std::string& userId) const {
    if (canaryTraffic_ <= 0 || canaryVersion_.empty()) {
        return Assignment{"stable", modelVersion_};
    }
    uint32_t bucket = util::javaFloorMod(static_cast<int32_t>(util::javaHash(userId + "|canary_v1")), 100);
    if (static_cast<int>(bucket) < canaryTraffic_) {
        return Assignment{"canary", canaryVersion_};
    }
    return Assignment{"stable", modelVersion_};
}

json::Value ArtifactRegistry::versionInfo() const {
    json::Value info = json::Value::objectValue();
    info.set("service", json::Value::of("rec-server-cpp"));
    info.set("artifact_version", json::Value::of(modelVersion_));
    info.set("index_version", json::Value::of(indexVersion_));
    const json::Value& build = manifest_.get("build");
    info.set("git_sha", json::Value::of(build.get("git_sha").asString("unknown")));
    info.set("build_id", json::Value::of(build.get("build_id").asString("unknown")));
    info.set("stable_version", json::Value::of(modelVersion_));
    info.set("canary_traffic", json::Value::of(canaryTraffic_));
    if (!canaryVersion_.empty()) {
        info.set("canary_version", json::Value::of(canaryVersion_));
    }
    if (build.has("data_manifest_sha256")) {
        info.set("data_manifest_sha256", build.get("data_manifest_sha256"));
    }
    return info;
}

}  // namespace rec
