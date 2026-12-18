package com.uc.drama.rec.experiment;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.dataformat.yaml.YAMLFactory;
import com.uc.drama.rec.config.RecProperties;

import jakarta.annotation.PostConstruct;

/**
 * 模块：实验分桶
 * 作用：按 user_id 稳定哈希分桶，下发 rank_fusion 权重与 recall_quota。
 */
@Component
public class ExperimentService {

    private static final Logger log = LoggerFactory.getLogger(ExperimentService.class);

    private static final Map<String, Double> DEFAULT_RANK_WEIGHTS = weights(
            "click", 0.25, "valid_play", 0.30, "finish", 0.25, "next_ep", 0.20);

    private static final Map<String, Integer> DEFAULT_QUOTAS = quotas(
            "popular", 30, "genre", 30, "vector", 30, "i2i", 20, "exploration", 12, "generative", 4);

    private final RecProperties properties;
    private final ObjectMapper yamlMapper = new ObjectMapper(new YAMLFactory());
    private volatile ExperimentConfig config = defaultConfig();

    public ExperimentService(RecProperties properties) {
        this.properties = properties;
    }

    @PostConstruct
    public synchronized void reload() {
        Path path = Path.of(properties.experimentConfig());
        if (!Files.isRegularFile(path)) {
            log.warn("experiment config not found path={} using defaults", path.toAbsolutePath());
            this.config = defaultConfig();
            return;
        }
        try {
            this.config = yamlMapper.readValue(path.toFile(), ExperimentConfig.class);
            log.info("experiment config loaded path={} version={} layers={}",
                    path.toAbsolutePath(), config.version(), config.layers().keySet());
        } catch (IOException e) {
            log.warn("experiment config invalid path={} using defaults", path.toAbsolutePath(), e);
            this.config = defaultConfig();
        }
    }

    public ExperimentSelection select(String userId) {
        BucketSelection rank = bucket(userId, "rank_fusion");
        BucketSelection recall = bucket(userId, "recall_quota");
        Map<String, Double> rankWeights = rank.config().weights().isEmpty()
                ? DEFAULT_RANK_WEIGHTS
                : rank.config().weights();
        Map<String, Integer> recallQuotas = recall.config().quotas().isEmpty()
                ? DEFAULT_QUOTAS
                : recall.config().quotas();
        String expBucket = "rank_fusion=" + rank.bucket() + ";recall_quota=" + recall.bucket();
        Map<String, String> layerBuckets = new LinkedHashMap<>();
        layerBuckets.put("rank_fusion", rank.bucket());
        layerBuckets.put("recall_quota", recall.bucket());
        return new ExperimentSelection(
                expBucket, layerBuckets, rankWeights, recallQuotas, rank.config().params());
    }

    public String version() {
        return config.version();
    }

    public int layerCount() {
        return config.layers().size();
    }

    private BucketSelection bucket(String userId, String layerName) {
        ExperimentLayer layer = config.layers().get(layerName);
        if (layer == null || layer.buckets().isEmpty()) {
            ExperimentBucket fallback = new ExperimentBucket(
                    1.0,
                    "rank_fusion".equals(layerName) ? DEFAULT_RANK_WEIGHTS : Map.of(),
                    "recall_quota".equals(layerName) ? DEFAULT_QUOTAS : Map.of(),
                    Map.of());
            return new BucketSelection(layerName, "A", fallback);
        }

        double percentile = Math.floorMod((userId + "|" + layer.salt()).hashCode(), 10_000) / 10_000.0;
        double cumulative = 0.0;
        ExperimentBucket last = null;
        String lastBucket = "A";
        for (Map.Entry<String, ExperimentBucket> entry : layer.buckets().entrySet()) {
            last = entry.getValue();
            lastBucket = entry.getKey();
            cumulative += entry.getValue().traffic();
            if (percentile < cumulative) {
                return new BucketSelection(layerName, entry.getKey(), entry.getValue());
            }
        }
        return new BucketSelection(layerName, lastBucket,
                last == null ? new ExperimentBucket(1.0, Map.of(), Map.of(), Map.of()) : last);
    }

    private static Map<String, Double> weights(Object... values) {
        Map<String, Double> result = new LinkedHashMap<>();
        for (int i = 0; i < values.length; i += 2) {
            result.put((String) values[i], ((Number) values[i + 1]).doubleValue());
        }
        return Map.copyOf(result);
    }

    private static Map<String, Integer> quotas(Object... values) {
        Map<String, Integer> result = new LinkedHashMap<>();
        for (int i = 0; i < values.length; i += 2) {
            result.put((String) values[i], ((Number) values[i + 1]).intValue());
        }
        return Map.copyOf(result);
    }

    private static ExperimentConfig defaultConfig() {
        Map<String, ExperimentBucket> rankBuckets = new LinkedHashMap<>();
        rankBuckets.put("A", new ExperimentBucket(0.5, DEFAULT_RANK_WEIGHTS, Map.of(), Map.of()));
        rankBuckets.put("B", new ExperimentBucket(
                0.5,
                DEFAULT_RANK_WEIGHTS,
                Map.of(),
                Map.of("use_decision_model", true)));

        Map<String, ExperimentBucket> recallBuckets = new LinkedHashMap<>();
        recallBuckets.put("A", new ExperimentBucket(0.5, Map.of(), DEFAULT_QUOTAS, Map.of()));
        recallBuckets.put("B", new ExperimentBucket(0.5, Map.of(), quotas(
                "popular", 24, "genre", 28, "vector", 38, "i2i", 22,
                "exploration", 18, "generative", 4), Map.of()));

        Map<String, ExperimentLayer> layers = new LinkedHashMap<>();
        layers.put("rank_fusion", new ExperimentLayer("rank_fusion_v1", rankBuckets));
        layers.put("recall_quota", new ExperimentLayer("recall_quota_v1", recallBuckets));
        return new ExperimentConfig("local-default", layers);
    }
}
