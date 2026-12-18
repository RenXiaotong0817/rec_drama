package com.uc.drama.rec.feature;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.uc.drama.rec.config.RecProperties;
import com.uc.drama.rec.rank.OnlineRankModel.DramaStat;
import com.uc.drama.rec.service.ArtifactRegistry;

import jakarta.annotation.PostConstruct;

/**
 * 模块：Artifact 特征仓
 * 作用：加载 feature_store.json（stable/canary），给精排拼特征。
 * 说明：本地替代 Redis/特征平台 KV。
 */
@Component
public class ArtifactFeatureStore {

    private static final Logger log = LoggerFactory.getLogger(ArtifactFeatureStore.class);

    private final RecProperties properties;
    private final ObjectMapper objectMapper;
    private final FeatureCache featureCache;
    private final ArtifactRegistry artifactRegistry;

    private volatile boolean ready;
    private volatile boolean fallback;
    private volatile String source = "missing";
    private volatile String detail = "not_loaded";
    private volatile String featureVersion = "none";
    private volatile String asOf = "";
    private volatile String activeStableVersion = "";
    private volatile Map<String, StoreSlot> slots = Map.of();

    public ArtifactFeatureStore(
            RecProperties properties,
            ObjectMapper objectMapper,
            FeatureCache featureCache,
            ArtifactRegistry artifactRegistry) {
        this.properties = properties;
        this.objectMapper = objectMapper;
        this.featureCache = featureCache;
        this.artifactRegistry = artifactRegistry;
    }

    private record StoreSlot(
            String featureVersion,
            String asOf,
            Map<String, DramaStat> dramas,
            Map<String, Integer> users) {
    }

    @PostConstruct
    public void reload() {
        load();
    }

    public synchronized void load() {
        featureCache.clear();
        Path root = Path.of(properties.artifactsDir());
        String stable = artifactRegistry.stableVersion();
        Map<String, StoreSlot> loaded = new LinkedHashMap<>();
        try {
            StoreSlot stableSlot = loadSlot(root, stable);
            if (stableSlot == null) {
                markMissing("feature_store.json not published in artifact " + stable);
                return;
            }
            loaded.put(stable, stableSlot);
            String canary = artifactRegistry.canaryVersion();
            if (canary != null && !canary.isBlank() && !canary.equals(stable)) {
                StoreSlot canarySlot = loadSlot(root, canary);
                if (canarySlot != null) {
                    loaded.put(canary, canarySlot);
                }
            }
            this.slots = Map.copyOf(loaded);
            this.activeStableVersion = stable;
            this.ready = true;
            this.fallback = false;
            this.source = "artifact";
            this.featureVersion = stableSlot.featureVersion();
            this.asOf = stableSlot.asOf();
            this.detail = "loaded feature_store versions=" + loaded.keySet();
            log.info("feature store loaded versions={} primary={}", loaded.keySet(), stable);
        } catch (IOException | RuntimeException e) {
            markFallback("failed to load feature_store", e);
        }
    }

    public boolean ready() {
        return ready;
    }

    public boolean fallback() {
        return fallback;
    }

    public String source() {
        return source;
    }

    public String detail() {
        return detail;
    }

    public String featureVersion() {
        return featureVersion;
    }

    public String asOf() {
        return asOf;
    }

    public Optional<Integer> getUserRecentFinish(String userId) {
        return getUserRecentFinish(userId, activeStableVersion);
    }

    public Optional<Integer> getUserRecentFinish(String userId, String artifactVersion) {
        if (!ready || userId == null) {
            return Optional.empty();
        }
        StoreSlot slot = slotFor(artifactVersion);
        if (slot == null) {
            return Optional.empty();
        }
        String cacheKey = "user_stats:" + artifactVersion + ":" + userId;
        return Optional.ofNullable(
                featureCache.getOrLoad(cacheKey, () -> slot.users().get(userId)));
    }

    public Optional<DramaStat> getDramaStat(String dramaId) {
        return getDramaStat(dramaId, activeStableVersion);
    }

    public Optional<DramaStat> getDramaStat(String dramaId, String artifactVersion) {
        if (!ready || dramaId == null) {
            return Optional.empty();
        }
        StoreSlot slot = slotFor(artifactVersion);
        if (slot == null) {
            return Optional.empty();
        }
        String cacheKey = "drama_stats:" + artifactVersion + ":" + dramaId;
        return Optional.ofNullable(
                featureCache.getOrLoad(cacheKey, () -> slot.dramas().get(dramaId)));
    }

    private StoreSlot slotFor(String artifactVersion) {
        if (artifactVersion != null && slots.containsKey(artifactVersion)) {
            return slots.get(artifactVersion);
        }
        return slots.get(activeStableVersion);
    }

    private StoreSlot loadSlot(Path root, String version) throws IOException {
        if (version == null || version.isBlank()) {
            return null;
        }
        Path storePath = root.resolve(version).resolve("feature_store.json");
        if (!Files.isRegularFile(storePath)) {
            return null;
        }
        JsonNode node = objectMapper.readTree(storePath.toFile());
        if (!"feature_store_v1".equals(node.path("format").asText())) {
            throw new IllegalStateException("unsupported feature_store format in " + version);
        }
        Map<String, DramaStat> dramas = new LinkedHashMap<>();
        for (Map.Entry<String, JsonNode> entry : node.path("dramas").properties()) {
            JsonNode stat = entry.getValue();
            dramas.put(entry.getKey(), new DramaStat(
                    stat.path("online_days").asInt(0),
                    stat.path("ctr").asDouble(0.0),
                    stat.path("finish_rate").asDouble(0.0)));
        }
        Map<String, Integer> users = new LinkedHashMap<>();
        for (Map.Entry<String, JsonNode> entry : node.path("users").properties()) {
            users.put(entry.getKey(), entry.getValue().path("recent_finish_cnt").asInt(0));
        }
        return new StoreSlot(
                node.path("feature_version").asText("unknown"),
                node.path("as_of").asText(""),
                Map.copyOf(dramas),
                Map.copyOf(users));
    }

    private void markMissing(String reason) {
        this.ready = false;
        this.fallback = false;
        this.source = "missing";
        this.detail = reason;
        this.featureVersion = "none";
        this.asOf = "";
        this.slots = Map.of();
        log.info("feature store disabled: {}", reason);
    }

    private void markFallback(String reason, Exception cause) {
        this.ready = false;
        this.fallback = true;
        this.source = "missing";
        this.detail = reason + ": " + cause.getMessage();
        this.featureVersion = "none";
        this.asOf = "";
        this.slots = Map.of();
        log.warn("feature store fallback: {} ({})", reason, cause.toString());
    }
}
