package com.uc.drama.rec.api;

import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.Map;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RestController;

import com.uc.drama.rec.experiment.ExperimentService;
import com.uc.drama.rec.feature.ArtifactFeatureStore;
import com.uc.drama.rec.feature.LocalCsvFeatureStore;
import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.rank.OnlineRankModel;
import com.uc.drama.rec.recall.VectorIndexHolder;
import com.uc.drama.rec.service.ArtifactRegistry;

/**
 * 模块：健康检查
 * 作用：GET /health，回报数据是否加载、artifact/模型/索引版本。
 */
@RestController
public class HealthController {

    private final LocalCsvFeatureStore featureStore;
    private final ArtifactRegistry artifactRegistry;
    private final ExperimentService experimentService;
    private final OnlineRankModel onlineRankModel;
    private final ArtifactFeatureStore artifactFeatureStore;
    private final VectorIndexHolder vectorIndexHolder;

    public HealthController(
            LocalCsvFeatureStore featureStore,
            ArtifactRegistry artifactRegistry,
            ExperimentService experimentService,
            OnlineRankModel onlineRankModel,
            ArtifactFeatureStore artifactFeatureStore,
            VectorIndexHolder vectorIndexHolder) {
        this.featureStore = featureStore;
        this.artifactRegistry = artifactRegistry;
        this.experimentService = experimentService;
        this.onlineRankModel = onlineRankModel;
        this.artifactFeatureStore = artifactFeatureStore;
        this.vectorIndexHolder = vectorIndexHolder;
    }

    @GetMapping("/health")
    public Map<String, Object> health() {
        FeatureSnapshot snapshot = featureStore.snapshot();
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("status", "UP");
        body.put("model_version", artifactRegistry.modelVersion());
        body.put("index_version", artifactRegistry.indexVersion());
        body.put("experiment_version", experimentService.version());
        body.put("rank_model_version", onlineRankModel.modelVersion());
        body.put("rank_model_source", onlineRankModel.source());
        body.put("rank_model_fallback", onlineRankModel.fallback());
        body.put("feature_store_version", artifactFeatureStore.featureVersion());
        body.put("feature_store_source", artifactFeatureStore.source());
        body.put("feature_store_fallback", artifactFeatureStore.fallback());
        body.put("index_type", vectorIndexHolder.indexType());
        body.put("vector_index_version", vectorIndexHolder.indexVersion());
        body.put("index_fallback", vectorIndexHolder.fallback());
        body.put("stable_version", artifactRegistry.stableVersion());
        body.put("canary_version",
                artifactRegistry.canaryVersion() == null || artifactRegistry.canaryVersion().isBlank()
                        ? null
                        : artifactRegistry.canaryVersion());
        body.put("canary_traffic", artifactRegistry.canaryTraffic());
        body.put("users", snapshot.userCount());
        body.put("dramas", snapshot.dramaCount());
        body.put("episodes", snapshot.episodeCount());
        body.put("data_loaded_at", snapshot.loadedAt().toString());
        body.put("checked_at", Instant.now().toString());
        return body;
    }
}
