package com.uc.drama.rec.api;

import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.Map;

import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

import com.uc.drama.rec.config.RecProperties;
import com.uc.drama.rec.experiment.ExperimentService;
import com.uc.drama.rec.feature.ArtifactFeatureStore;
import com.uc.drama.rec.feature.FeatureCache;
import com.uc.drama.rec.feature.LocalCsvFeatureStore;
import com.uc.drama.rec.rank.DecisionFusion;
import com.uc.drama.rec.rank.OnlineRankModel;
import com.uc.drama.rec.recall.LocalGenerativeRecallClient;
import com.uc.drama.rec.recall.VectorIndexHolder;
import com.uc.drama.rec.service.ArtifactRegistry;

/**
 * 模块：管理接口
 * 作用：POST /admin/reload，热加载 seed/artifact/实验配置（需 admin token）。
 */
@RestController
public class AdminController {

    private final RecProperties properties;
    private final LocalCsvFeatureStore featureStore;
    private final ArtifactRegistry artifactRegistry;
    private final ExperimentService experimentService;
    private final OnlineRankModel onlineRankModel;
    private final DecisionFusion decisionFusion;
    private final ArtifactFeatureStore artifactFeatureStore;
    private final VectorIndexHolder vectorIndexHolder;
    private final LocalGenerativeRecallClient generativeRecallClient;
    private final FeatureCache featureCache;

    public AdminController(
            RecProperties properties,
            LocalCsvFeatureStore featureStore,
            ArtifactRegistry artifactRegistry,
            ExperimentService experimentService,
            OnlineRankModel onlineRankModel,
            DecisionFusion decisionFusion,
            ArtifactFeatureStore artifactFeatureStore,
            VectorIndexHolder vectorIndexHolder,
            LocalGenerativeRecallClient generativeRecallClient,
            FeatureCache featureCache) {
        this.properties = properties;
        this.featureStore = featureStore;
        this.artifactRegistry = artifactRegistry;
        this.experimentService = experimentService;
        this.onlineRankModel = onlineRankModel;
        this.decisionFusion = decisionFusion;
        this.artifactFeatureStore = artifactFeatureStore;
        this.vectorIndexHolder = vectorIndexHolder;
        this.generativeRecallClient = generativeRecallClient;
        this.featureCache = featureCache;
    }

    @PostMapping("/admin/reload")
    public Map<String, Object> reload(
            @RequestHeader(value = "X-Admin-Token", required = false) String token) {
        if (!properties.adminToken().equals(token)) {
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "invalid admin token");
        }
        artifactRegistry.reload();
        experimentService.reload();
        featureStore.reload();
        featureCache.clear();
        artifactFeatureStore.reload();
        vectorIndexHolder.reload();
        onlineRankModel.reload();
        decisionFusion.reload();
        generativeRecallClient.reload();
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("status", "reloaded");
        body.put("model_version", artifactRegistry.modelVersion());
        body.put("index_version", artifactRegistry.indexVersion());
        body.put("rank_model_source", onlineRankModel.source());
        body.put("rank_model_fallback", onlineRankModel.fallback());
        body.put("decision_model_source", decisionFusion.source());
        body.put("decision_model_fallback", decisionFusion.fallback());
        body.put("decision_model_ready", decisionFusion.ready());
        body.put("feature_store_source", artifactFeatureStore.source());
        body.put("index_type", vectorIndexHolder.indexType());
        body.put("stable_version", artifactRegistry.stableVersion());
        body.put("canary_version",
                artifactRegistry.canaryVersion().isBlank() ? null : artifactRegistry.canaryVersion());
        body.put("canary_traffic", artifactRegistry.canaryTraffic());
        body.put("generative_source", generativeRecallClient.source());
        body.put("generative_ready", generativeRecallClient.ready());
        body.put("checked_at", Instant.now().toString());
        return body;
    }
}
