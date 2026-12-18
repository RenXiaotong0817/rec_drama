// 模块：服务入口
// 作用：解析配置、装配组件、启动 HTTP 服务。
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include "rec/http.hpp"
#include "rec/metrics.hpp"
#include "rec/service.hpp"
#include "rec/types.hpp"

namespace {

std::string defaultConfigPath() {
    const char* configured = std::getenv("REC_CONFIG");
    if (configured != nullptr && *configured != '\0') return configured;
    const std::string local = "./conf/local/application.yml";
    if (std::ifstream(local).good()) return local;
    return "./online/rec-server-java/src/main/resources/application.yml";
}

int portFromAddr(const std::string& addr) {
    size_t colon = addr.find(':');
    std::string port = colon == std::string::npos ? addr : addr.substr(colon + 1);
    try {
        return std::stoi(port);
    } catch (...) {
        return 8080;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string configPath = defaultConfigPath();
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--config" && i + 1 < argc) {
            configPath = argv[i + 1];
            ++i;
        } else if (arg.rfind("--config=", 0) == 0) {
            configPath = arg.substr(9);
        }
    }

    rec::Config config = rec::Config::load(configPath);
    rec::InMemoryMetrics metrics;
    rec::Recommender recommender(config, metrics);
    try {
        recommender.bootstrap();
    } catch (const std::exception& exception) {
        std::cerr << "failed to start recommendation service: " << exception.what() << std::endl;
        return 1;
    }

    int port = portFromAddr(config.addr);
    std::cout << "data_dir=" << config.dataDir << " artifacts_dir=" << config.artifactsDir
              << " config=" << configPath << std::endl;
    return rec::serveHttp(recommender, metrics, config.adminToken, port);
}
