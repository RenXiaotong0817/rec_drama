// 模块：artifact 注册表
// 作用：读取 artifacts/current、canary 指针，按用户稳定分流 stable/canary。
#pragma once

#include <string>

#include "rec/json.hpp"

namespace rec {

class VersionSink {
public:
    virtual ~VersionSink() = default;
    virtual void setArtifactVersions(const std::string& stable, const std::string& canary) = 0;
};

struct Assignment {
    std::string role;
    std::string version;
};

class ArtifactRegistry {
public:
    ArtifactRegistry(std::string root, VersionSink* sink);

    void reload();
    Assignment assign(const std::string& userId) const;
    std::string version() const { return modelVersion_; }
    std::string indexVersion() const { return indexVersion_; }
    std::string canaryVersion() const { return canaryVersion_; }
    int canaryTraffic() const { return canaryTraffic_; }
    json::Value versionInfo() const;

private:
    std::string root_;
    VersionSink* sink_ = nullptr;
    std::string modelVersion_ = "mock-0.1.0";
    std::string indexVersion_ = "local-index";
    std::string canaryVersion_;
    int canaryTraffic_ = 0;
    json::Value manifest_ = json::Value::objectValue();
};

}  // namespace rec
