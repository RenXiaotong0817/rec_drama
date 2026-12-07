package com.uc.drama.rec.api;

import java.util.LinkedHashMap;
import java.util.Map;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RestController;

import com.uc.drama.rec.config.RecProperties;
import com.uc.drama.rec.experiment.ExperimentService;
import com.uc.drama.rec.feature.ArtifactFeatureStore;
import com.uc.drama.rec.rank.DecisionFusion;
import com.uc.drama.rec.rank.OnlineRankModel;
import com.uc.drama.rec.recall.LocalGenerativeRecallClient;
import com.uc.drama.rec.recall.VectorIndexHolder;
import com.uc.drama.rec.service.ArtifactRegistry;

/**
 * 模块：版本信息接口
 * 作用：暴露当前 stable/canary、精排模型、特征仓、向量/生成式索引版本。
 */
@RestController
public class VersionController {

    private final RecProperties properties;
    private final ArtifactRegistry artifactRegistry;
    private final ExperimentService experimentService;
    private final OnlineRankModel onlineRankModel;
    private final DecisionFusion decisionFusion;
    private final ArtifactFeatureStore artifactFeatureStore;
    private final VectorIndexHolder vectorIndexHolder;
    private final LocalGenerativeRecallClient generativeRecallClient;

    public VersionController(
            RecProperties properties,
            ArtifactRegistry artifactRegistry,
            ExperimentService experimentService,
            OnlineRankModel onlineRankModel,
            DecisionFusion decisionFusion,
            ArtifactFeatureStore artifactFeatureStore,
            VectorIndexHolder vectorIndexHolder,
            LocalGenerativeRecallClient generativeRecallClient) {
        this.properties = properties;
        this.artifactRegistry = artifactRegistry;
        this.experimentService = experimentService;
        this.onlineRankModel = onlineRankModel;
        this.decisionFusion = decisionFusion;
        this.artifactFeatureStore = artifactFeatureStore;
        this.vectorIndexHolder = vectorIndexHolder;
        this.generativeRecallClient = generativeRecallClient;
    }

    @GetMapping("/api/v1/version")
    public Map<String, Object> version() {
        Map<String, Object> body = new LinkedHashMap<>(artifactRegistry.versionInfo());
        body.put("config_version", experimentService.version());
        body.put("data_dir", properties.dataDir());
        body.put("artifacts_dir", properties.artifactsDir());
        body.put("experiment_config", properties.experimentConfig());
        body.put("rank_model_version", onlineRankModel.modelVersion());
        body.put("rank_model_source", onlineRankModel.source());
        body.put("rank_model_fallback", onlineRankModel.fallback());
        body.put("rank_model_feature_version", onlineRankModel.featureVersion());
        body.put("rank_model_detail", onlineRankModel.detail());
        body.put("decision_model_version", decisionFusion.modelVersion());
        body.put("decision_model_source", decisionFusion.source());
        body.put("decision_model_fallback", decisionFusion.fallback());
        body.put("decision_model_ready", decisionFusion.ready());
        body.put("decision_model_train_label", decisionFusion.trainLabel());
        body.put("decision_model_detail", decisionFusion.detail());
        body.put("feature_store_version", artifactFeatureStore.featureVersion());
        body.put("feature_store_source", artifactFeatureStore.source());
        body.put("feature_store_fallback", artifactFeatureStore.fallback());
        body.put("feature_store_as_of", artifactFeatureStore.asOf());
        body.put("index_type", vectorIndexHolder.indexType());
        body.put("vector_index_version", vectorIndexHolder.indexVersion());
        body.put("index_fallback", vectorIndexHolder.fallback());
        body.put("stable_version", artifactRegistry.stableVersion());
        body.put("canary_version", blankToNull(artifactRegistry.canaryVersion()));
        body.put("canary_traffic", artifactRegistry.canaryTraffic());
        body.put("generative_source", generativeRecallClient.source());
        body.put("generative_version", generativeRecallClient.version());
        body.put("generative_ready", generativeRecallClient.ready());
        body.put("generative_drama_count", generativeRecallClient.dramaCount());
        return body;
    }

    private static String blankToNull(String value) {
        return value == null || value.isBlank() ? null : value;
    }
}
