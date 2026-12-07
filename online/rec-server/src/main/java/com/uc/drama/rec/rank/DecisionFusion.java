package com.uc.drama.rec.rank;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.uc.drama.rec.config.RecProperties;
import com.uc.drama.rec.service.ArtifactAssignment;
import com.uc.drama.rec.service.ArtifactRegistry;

import jakarta.annotation.PostConstruct;

/**
 * 模块：决策融合
 * 作用：把多任务分融成最终 decision score；模型缺失时回退实验 rank_fusion 权重。
 */
@Component
public class DecisionFusion {

    private static final Logger log = LoggerFactory.getLogger(DecisionFusion.class);
    private static final List<String> DEFAULT_TASKS = List.of("click", "valid_play", "finish", "next_ep");

    private final RecProperties properties;
    private final ObjectMapper objectMapper;
    private final ArtifactRegistry artifactRegistry;

    private volatile boolean ready;
    private volatile boolean fallback;
    private volatile String source = "exp_rank_fusion";
    private volatile String modelVersion = "none";
    private volatile String detail = "not_loaded";
    private volatile String trainLabel = "";
    private volatile String activeStableVersion = "";
    private volatile Map<String, ModelSlot> slots = Map.of();

    private record ModelSlot(
            String modelVersion,
            String trainLabel,
            Map<String, Double> weights,
            double bias) {
    }

    public DecisionFusion(
            RecProperties properties,
            ObjectMapper objectMapper,
            ArtifactRegistry artifactRegistry) {
        this.properties = properties;
        this.objectMapper = objectMapper;
        this.artifactRegistry = artifactRegistry;
    }

    @PostConstruct
    public void reload() {
        load();
    }

    public synchronized void load() {
        Path root = Path.of(properties.artifactsDir());
        String stable = artifactRegistry.stableVersion();
        Map<String, ModelSlot> loaded = new LinkedHashMap<>();
        try {
            ModelSlot stableSlot = loadSlot(root, stable);
            if (stableSlot == null) {
                markMissing("decision_model.json not published in artifact " + stable);
                return;
            }
            loaded.put(stable, stableSlot);
            String canary = artifactRegistry.canaryVersion();
            if (canary != null && !canary.isBlank() && !canary.equals(stable)) {
                ModelSlot canarySlot = loadSlot(root, canary);
                if (canarySlot != null) {
                    loaded.put(canary, canarySlot);
                }
            }
            this.slots = Map.copyOf(loaded);
            this.activeStableVersion = stable;
            this.ready = true;
            this.fallback = false;
            this.source = "learned_linear";
            this.modelVersion = stableSlot.modelVersion();
            this.trainLabel = stableSlot.trainLabel();
            this.detail = "loaded decision_model versions=" + loaded.keySet();
            log.info("decision fusion loaded versions={} primary={} label={} weights={}",
                    loaded.keySet(), stable, trainLabel, stableSlot.weights());
        } catch (IOException | RuntimeException e) {
            markFallback("failed to load decision_model.json", e);
        }
    }

    public boolean ready() {
        return ready;
    }

    public boolean fallback() {
        return fallback;
    }

    public String source() {
        return ready ? source : "exp_rank_fusion";
    }

    public String modelVersion() {
        return modelVersion;
    }

    public String detail() {
        return detail;
    }

    public String trainLabel() {
        return trainLabel;
    }

    public double fuse(String userId, Map<String, Double> taskScores) {
        if (!ready) {
            throw new IllegalStateException("decision fusion not ready");
        }
        ArtifactAssignment assignment = artifactRegistry.assign(userId);
        ModelSlot slot = slotFor(assignment.version());
        if (slot == null) {
            throw new IllegalStateException("decision model slot missing for " + assignment.version());
        }
        double total = slot.bias();
        for (String task : DEFAULT_TASKS) {
            total += slot.weights().getOrDefault(task, 0.0) * taskScores.getOrDefault(task, 0.0);
        }
        return total;
    }

    private ModelSlot slotFor(String version) {
        if (version != null && slots.containsKey(version)) {
            return slots.get(version);
        }
        return slots.get(activeStableVersion);
    }

    private ModelSlot loadSlot(Path root, String version) throws IOException {
        if (version == null || version.isBlank() || "mock-0.1.0".equals(version)) {
            return null;
        }
        Path path = root.resolve(version).resolve("decision_model.json");
        if (!Files.isRegularFile(path)) {
            return null;
        }
        JsonNode node = objectMapper.readTree(path.toFile());
        if (!"decision_linear_v1".equals(node.path("format").asText())) {
            throw new IllegalStateException("unsupported decision model format in " + version);
        }
        Map<String, Double> parsed = new LinkedHashMap<>();
        for (String task : DEFAULT_TASKS) {
            parsed.put(task, node.path("weights").path(task).asDouble(0.0));
        }
        return new ModelSlot(
                node.path("model_version").asText("unknown"),
                node.path("train_label").asText(""),
                Map.copyOf(parsed),
                node.path("bias").asDouble(0.0));
    }

    private void markMissing(String reason) {
        this.ready = false;
        this.fallback = false;
        this.source = "exp_rank_fusion";
        this.modelVersion = "none";
        this.detail = reason;
        this.trainLabel = "";
        this.activeStableVersion = "";
        this.slots = Map.of();
        log.info("decision fusion disabled: {}", reason);
    }

    private void markFallback(String reason, Exception cause) {
        this.ready = false;
        this.fallback = true;
        this.source = "exp_rank_fusion";
        this.modelVersion = "none";
        this.detail = reason + ": " + cause.getMessage();
        this.trainLabel = "";
        this.activeStableVersion = "";
        this.slots = Map.of();
        log.warn("decision fusion fallback: {} ({})", reason, cause.toString());
    }
}
