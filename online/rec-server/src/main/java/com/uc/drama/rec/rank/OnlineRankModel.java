package com.uc.drama.rec.rank;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.uc.drama.rec.config.RecProperties;
import com.uc.drama.rec.feature.ArtifactFeatureStore;
import com.uc.drama.rec.model.Candidate;
import com.uc.drama.rec.model.Drama;
import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.UserProfile;
import com.uc.drama.rec.service.ArtifactAssignment;
import com.uc.drama.rec.service.ArtifactRegistry;

import jakarta.annotation.PostConstruct;

/**
 * 模块：在线精排推理
 * 作用：加载 rank_model.json，做 hashed 多任务逻辑回归打分（无 ONNX 依赖）。
 */
@Component
public class OnlineRankModel {

    private static final Logger log = LoggerFactory.getLogger(OnlineRankModel.class);
    private static final List<String> DEFAULT_TASKS = List.of("click", "valid_play", "finish", "next_ep");
    private static final long FNV_OFFSET = 1469598103934665603L;
    private static final long FNV_PRIME = 1099511628211L;

    private final RecProperties properties;
    private final ObjectMapper objectMapper;
    private final ArtifactFeatureStore artifactFeatureStore;
    private final ArtifactRegistry artifactRegistry;

    private volatile boolean ready;
    private volatile boolean fallback;
    private volatile String detail = "not_loaded";
    private volatile String source = "p0_rules";
    private volatile String modelVersion = "p0-rules";
    private volatile String featureVersion = "none";
    private volatile int dimension;
    private volatile String activeStableVersion = "";
    private volatile Map<String, ModelSlot> slots = Map.of();

    public OnlineRankModel(
            RecProperties properties,
            ObjectMapper objectMapper,
            ArtifactFeatureStore artifactFeatureStore,
            ArtifactRegistry artifactRegistry) {
        this.properties = properties;
        this.objectMapper = objectMapper;
        this.artifactFeatureStore = artifactFeatureStore;
        this.artifactRegistry = artifactRegistry;
    }

    public record DramaStat(int onlineDays, double ctr, double finishRate) {
    }

    private record ModelSlot(
            String modelVersion,
            String featureVersion,
            int dimension,
            List<String> tasks,
            Map<String, Map<Integer, Double>> weights,
            Map<String, DramaStat> dramaStats,
            Map<String, Integer> recentFinishByUser) {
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
                markMissing("rank_model.json not published in artifact " + stable);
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
            this.source = "hashed_linear_model";
            this.modelVersion = stableSlot.modelVersion();
            this.featureVersion = stableSlot.featureVersion();
            this.dimension = stableSlot.dimension();
            this.detail = "loaded rank_model versions=" + loaded.keySet();
            log.info("online rank model loaded versions={} primary={} feature_version={} dimension={}",
                    loaded.keySet(), stable, featureVersion, dimension);
        } catch (IOException | RuntimeException e) {
            markFallback("failed to load rank_model.json", e);
        }
    }

    public boolean ready() {
        return ready;
    }

    public boolean fallback() {
        return fallback;
    }

    public String detail() {
        return detail;
    }

    public String source() {
        return source;
    }

    public String modelVersion() {
        return modelVersion;
    }

    public String featureVersion() {
        return featureVersion;
    }

    public int dimension() {
        return dimension;
    }

    public Map<String, Double> predict(
            UserProfile user,
            Candidate candidate,
            FeatureSnapshot snapshot,
            String channel,
            int pos) {
        ArtifactAssignment assignment = artifactRegistry.assign(user.userId());
        ModelSlot slot = slotFor(assignment.version());
        if (slot == null) {
            throw new IllegalStateException("rank model slot missing for " + assignment.version());
        }
        List<String> features = featureNames(user, candidate, snapshot, channel, pos, assignment.version(), slot);
        double[] scores = new double[slot.tasks().size()];
        for (String name : features) {
            int index = (int) Long.remainderUnsigned(fnv1a(name), slot.dimension());
            for (int t = 0; t < slot.tasks().size(); t++) {
                Map<Integer, Double> taskWeights = slot.weights().get(slot.tasks().get(t));
                if (taskWeights == null) {
                    continue;
                }
                Double value = taskWeights.get(index);
                if (value != null) {
                    scores[t] += value;
                }
            }
        }
        Map<String, Double> result = new LinkedHashMap<>();
        for (int t = 0; t < slot.tasks().size(); t++) {
            result.put(slot.tasks().get(t), sigmoid(scores[t]));
        }
        return result;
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
        Path modelPath = root.resolve(version).resolve("rank_model.json");
        if (!Files.isRegularFile(modelPath)) {
            return null;
        }
        return parse(objectMapper.readTree(modelPath.toFile()));
    }

    private ModelSlot parse(JsonNode node) {
        int dim = node.path("dimension").asInt(0);
        if (dim <= 0) {
            throw new IllegalStateException("rank model dimension must be positive");
        }
        List<String> parsedTasks = new ArrayList<>();
        for (JsonNode taskNode : node.path("tasks")) {
            String name = taskNode.asText();
            if (!name.isBlank()) {
                parsedTasks.add(name);
            }
        }
        if (parsedTasks.isEmpty()) {
            parsedTasks = DEFAULT_TASKS;
        }

        JsonNode weightNode = node.path("weights");
        if (!weightNode.isObject()) {
            throw new IllegalStateException("rank model weights must be an object");
        }
        Map<String, Map<Integer, Double>> parsedWeights = new LinkedHashMap<>();
        for (String task : parsedTasks) {
            JsonNode taskNode = weightNode.path(task);
            Map<Integer, Double> taskWeights = new LinkedHashMap<>();
            for (Map.Entry<String, JsonNode> entry : taskNode.properties()) {
                double value = entry.getValue().asDouble(0.0);
                if (value != 0.0) {
                    taskWeights.put(Integer.parseInt(entry.getKey()), value);
                }
            }
            parsedWeights.put(task, taskWeights);
        }

        Map<String, DramaStat> parsedDrama = new LinkedHashMap<>();
        for (Map.Entry<String, JsonNode> entry : node.path("stats").path("drama").properties()) {
            JsonNode stat = entry.getValue();
            parsedDrama.put(entry.getKey(), new DramaStat(
                    stat.path("online_days").asInt(0),
                    stat.path("ctr").asDouble(0.0),
                    stat.path("finish_rate").asDouble(0.0)));
        }
        Map<String, Integer> parsedUsers = new LinkedHashMap<>();
        for (Map.Entry<String, JsonNode> entry : node.path("stats").path("user").properties()) {
            parsedUsers.put(entry.getKey(), entry.getValue().path("recent_finish_cnt").asInt(0));
        }

        return new ModelSlot(
                node.path("model_version").asText("unknown"),
                node.path("feature_version").asText("unknown"),
                dim,
                List.copyOf(parsedTasks),
                Map.copyOf(parsedWeights),
                Map.copyOf(parsedDrama),
                Map.copyOf(parsedUsers));
    }

    private List<String> featureNames(
            UserProfile user,
            Candidate candidate,
            FeatureSnapshot snapshot,
            String channel,
            int pos,
            String artifactVersion,
            ModelSlot slot) {
        Drama drama = candidate.drama();
        List<String> features = new ArrayList<>(24);
        features.add("bias");
        features.add("channel=" + (channel == null ? "" : channel));
        features.add("pos=" + bucket(pos));
        features.add("duration=" + durationBucket(candidate.episode().durationMs()));
        features.add("same_next=0");
        features.add("cold=0");
        features.add("progress=0");

        List<String> declaredGenres = user.declaredGenres();
        for (int i = 0; i < Math.min(3, declaredGenres.size()); i++) {
            features.add("u_genre=" + declaredGenres.get(i));
        }
        List<String> tags = user.newsInterestTags();
        for (int i = 0; i < Math.min(2, tags.size()); i++) {
            features.add("u_tag=" + tags.get(i));
        }
        features.add("u_active7=" + bucket(user.activeDays7()));
        features.add("u_follow=" + bucket(user.followRate() * 100.0));
        int recentFinish = artifactFeatureStore.getUserRecentFinish(user.userId(), artifactVersion)
                .orElseGet(() -> slot.recentFinishByUser().getOrDefault(user.userId(), 0));
        features.add("u_recent_finish=" + bucket(recentFinish));

        features.add("d_genre=" + nullSafe(drama.genre()));
        features.add("d_status=" + nullSafe(drama.seriesStatus()));
        features.add("d_new=" + (drama.isNew() ? "1" : "0"));
        features.add("d_heat=" + bucket(drama.heatPrior() * 100.0));
        DramaStat stat = artifactFeatureStore.getDramaStat(drama.dramaId(), artifactVersion)
                .orElseGet(() -> slot.dramaStats().get(drama.dramaId()));
        double ctr = stat == null ? 0.0 : stat.ctr();
        double finishRate = stat == null ? 0.0 : stat.finishRate();
        int onlineDays = stat == null ? 0 : stat.onlineDays();
        features.add("d_ctr=" + bucket(ctr * 100.0));
        features.add("d_finish=" + bucket(finishRate * 100.0));
        features.add("d_online=" + bucket(onlineDays));

        List<String> session = user.sessionDramaIds();
        List<String> longTerm = user.longTermDramaIds();
        int progressSize = snapshot.progressByUser()
                .getOrDefault(user.userId(), Map.of())
                .size();
        features.add("s_session=" + bucket(session.size()));
        features.add("s_long=" + bucket(longTerm.size()));
        features.add("s_progress=" + bucket(progressSize));
        if (!session.isEmpty()) {
            features.add("s_last=" + session.get(session.size() - 1));
        }
        return features;
    }

    private void markMissing(String reason) {
        this.ready = false;
        this.fallback = false;
        this.source = "p0_rules";
        this.detail = reason;
        this.slots = Map.of();
        log.info("online rank model disabled: {}", reason);
    }

    private void markFallback(String reason, Exception cause) {
        this.ready = false;
        this.fallback = true;
        this.source = "p0_rules";
        this.detail = reason + ": " + cause.getMessage();
        this.slots = Map.of();
        log.warn("online rank model fallback to P0 rules: {} ({})", reason, cause.toString());
    }

    private int durationBucket(long durationMs) {
        if (durationMs < 70_000) {
            return 1;
        }
        if (durationMs < 110_000) {
            return 2;
        }
        if (durationMs < 150_000) {
            return 3;
        }
        return 4;
    }

    private String bucket(double value) {
        if (value <= 0) {
            return "0";
        }
        return Integer.toString(Math.min(10, (int) Math.log1p(value)));
    }

    private String bucket(long value) {
        return bucket((double) value);
    }

    private String nullSafe(String value) {
        return value == null ? "" : value;
    }

    private double sigmoid(double value) {
        return 1.0 / (1.0 + Math.exp(-value));
    }

    static long fnv1a(String value) {
        long hash = FNV_OFFSET;
        byte[] bytes = value.getBytes(StandardCharsets.UTF_8);
        for (byte b : bytes) {
            hash ^= (b & 0xFF);
            hash *= FNV_PRIME;
        }
        return hash;
    }
}
