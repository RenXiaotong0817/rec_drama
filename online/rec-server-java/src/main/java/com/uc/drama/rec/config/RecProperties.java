package com.uc.drama.rec.config;

import java.util.List;

import org.springframework.boot.context.properties.ConfigurationProperties;

/**
 * 模块：推荐服务配置
 * 作用：绑定 conf 中 rec.*（数据目录、超时、召回配额、重排约束等）。
 */
@ConfigurationProperties(prefix = "rec")
public record RecProperties(
        String dataDir,
        String artifactsDir,
        String experimentConfig,
        String adminToken,
        int totalTimeoutMs,
        int recallTimeoutMs,
        int recallThreads,
        int defaultRecallQuota,
        int prerankLimit,
        int rankLimit,
        int defaultPageSize,
        int maxPerGenre,
        int maxNewDramaSlots,
        List<String> blacklistDramas
) {
    public RecProperties {
        dataDir = dataDir == null || dataDir.isBlank() ? "./data/seed" : dataDir;
        artifactsDir = artifactsDir == null || artifactsDir.isBlank() ? "./artifacts" : artifactsDir;
        experimentConfig = experimentConfig == null || experimentConfig.isBlank()
                ? "./conf/local/exp_layers.yaml"
                : experimentConfig;
        adminToken = adminToken == null ? "local-admin-token" : adminToken;
        totalTimeoutMs = totalTimeoutMs <= 0 ? 120 : totalTimeoutMs;
        recallTimeoutMs = recallTimeoutMs <= 0 ? 40 : recallTimeoutMs;
        recallThreads = recallThreads <= 0 ? 8 : recallThreads;
        defaultRecallQuota = defaultRecallQuota <= 0 ? 30 : defaultRecallQuota;
        prerankLimit = prerankLimit <= 0 ? 240 : prerankLimit;
        rankLimit = rankLimit <= 0 ? 120 : rankLimit;
        defaultPageSize = defaultPageSize <= 0 ? 10 : defaultPageSize;
        maxPerGenre = maxPerGenre <= 0 ? 3 : maxPerGenre;
        maxNewDramaSlots = maxNewDramaSlots < 0 ? 0 : maxNewDramaSlots;
        blacklistDramas = blacklistDramas == null ? List.of() : List.copyOf(blacklistDramas);
    }
}
