package com.uc.drama.rec.recall;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.context.annotation.Primary;
import org.springframework.stereotype.Component;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.uc.drama.rec.config.RecProperties;
import com.uc.drama.rec.model.Drama;
import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.ScoredDrama;
import com.uc.drama.rec.model.UserProfile;
import com.uc.drama.rec.service.ArtifactAssignment;
import com.uc.drama.rec.service.ArtifactRegistry;

import jakarta.annotation.PostConstruct;

/**
 * 模块：本地生成式召回客户端
 * 作用：用标题 embedding 近邻检索（与 nearline local_hash 同方案）；在线不调外部 embedding API。
 */
@Component
@Primary
public class LocalGenerativeRecallClient implements GenerativeRecallClient {

    private static final Logger log = LoggerFactory.getLogger(LocalGenerativeRecallClient.class);
    private static final int HASH_DIM = 64;
    private static final long FNV_OFFSET = 1469598103934665603L;
    private static final long FNV_PRIME = 1099511628211L;

    private final RecProperties properties;
    private final ObjectMapper objectMapper;
    private final ArtifactRegistry artifactRegistry;

    private volatile boolean ready;
    private volatile String source = "missing";
    private volatile String version = "none";
    private volatile int dramaCount;
    private volatile String detail = "not_loaded";
    private volatile String activeStableVersion = "";
    private volatile Map<String, IndexSlot> slots = Map.of();

    public LocalGenerativeRecallClient(
            RecProperties properties,
            ObjectMapper objectMapper,
            ArtifactRegistry artifactRegistry) {
        this.properties = properties;
        this.objectMapper = objectMapper;
        this.artifactRegistry = artifactRegistry;
    }

    private record IndexSlot(
            String source,
            String version,
            int dimension,
            Map<String, double[]> embeddings) {
    }

    @PostConstruct
    public void reload() {
        load();
    }

    public synchronized void load() {
        Path root = Path.of(properties.artifactsDir());
        String stable = artifactRegistry.stableVersion();
        Map<String, IndexSlot> loaded = new LinkedHashMap<>();
        try {
            IndexSlot stableSlot = loadSlot(root, stable);
            if (stableSlot == null) {
                markMissing("generative index missing in artifact " + stable);
                return;
            }
            loaded.put(stable, stableSlot);
            String canary = artifactRegistry.canaryVersion();
            if (canary != null && !canary.isBlank() && !canary.equals(stable)) {
                IndexSlot canarySlot = loadSlot(root, canary);
                if (canarySlot != null) {
                    loaded.put(canary, canarySlot);
                }
            }
            this.slots = Map.copyOf(loaded);
            this.activeStableVersion = stable;
            this.ready = true;
            this.source = stableSlot.source();
            this.version = stableSlot.version();
            this.dramaCount = stableSlot.embeddings().size();
            this.detail = "loaded generative index versions=" + loaded.keySet();
            log.info("generative recall loaded versions={} source={} dim={} size={}",
                    loaded.keySet(), source, stableSlot.dimension(), dramaCount);
        } catch (IOException | RuntimeException e) {
            markMissing("failed to load generative index: " + e.getMessage());
            log.warn("generative recall disabled", e);
        }
    }

    public boolean ready() {
        return ready;
    }

    public String source() {
        return source;
    }

    public String version() {
        return version;
    }

    public int dramaCount() {
        return dramaCount;
    }

    public String detail() {
        return detail;
    }

    @Override
    public List<ScoredDrama> recall(UserProfile user, FeatureSnapshot snapshot, int limit) {
        if (!ready || limit <= 0) {
            return List.of();
        }
        try {
            ArtifactAssignment assignment = artifactRegistry.assign(user.userId());
            IndexSlot slot = slotFor(assignment.version());
            if (slot == null || slot.embeddings().isEmpty()) {
                return List.of();
            }
            double[] query = buildQueryVector(user, snapshot, slot);
            if (query == null) {
                return List.of();
            }
            PriorityQueue<ScoredDrama> heap = new PriorityQueue<>(
                    Comparator.comparingDouble(ScoredDrama::score));
            for (Map.Entry<String, double[]> entry : slot.embeddings().entrySet()) {
                String dramaId = entry.getKey();
                if (!snapshot.dramas().containsKey(dramaId)) {
                    continue;
                }
                double score = dot(query, entry.getValue());
                if (score <= 0.0) {
                    continue;
                }
                ScoredDrama scored = new ScoredDrama(dramaId, score, "generative");
                if (heap.size() < limit) {
                    heap.offer(scored);
                } else if (score > heap.peek().score()) {
                    heap.poll();
                    heap.offer(scored);
                }
            }
            List<ScoredDrama> result = new ArrayList<>(heap);
            result.sort(Comparator.comparingDouble(ScoredDrama::score).reversed()
                    .thenComparing(ScoredDrama::dramaId));
            return result;
        } catch (RuntimeException e) {
            log.warn("generative recall failed for user={}: {}", user.userId(), e.toString());
            return List.of();
        }
    }

    private IndexSlot slotFor(String artifactVersion) {
        if (artifactVersion != null && slots.containsKey(artifactVersion)) {
            return slots.get(artifactVersion);
        }
        return slots.get(activeStableVersion);
    }

    private IndexSlot loadSlot(Path root, String artifactVersion) throws IOException {
        if (artifactVersion == null || artifactVersion.isBlank() || "mock-0.1.0".equals(artifactVersion)) {
            return null;
        }
        Path dir = root.resolve(artifactVersion);
        Path embPath = dir.resolve("title_embeddings.json");
        Path manifestPath = dir.resolve("generative_manifest.json");
        if (!Files.isRegularFile(embPath) || !Files.isRegularFile(manifestPath)) {
            return null;
        }
        JsonNode manifest = objectMapper.readTree(manifestPath.toFile());
        JsonNode embNode = objectMapper.readTree(embPath.toFile());
        Map<String, double[]> embeddings = new LinkedHashMap<>();
        embNode.fields().forEachRemaining(entry -> {
            JsonNode arr = entry.getValue();
            double[] values = new double[arr.size()];
            for (int i = 0; i < arr.size(); i++) {
                values[i] = arr.get(i).asDouble();
            }
            embeddings.put(entry.getKey(), values);
        });
        int dim = manifest.path("dimension").asInt(
                embeddings.isEmpty() ? HASH_DIM : embeddings.values().iterator().next().length);
        return new IndexSlot(
                manifest.path("embedding_source").asText("local_hash"),
                manifest.path("version").asText("unknown"),
                dim,
                Map.copyOf(embeddings));
    }

    private double[] buildQueryVector(UserProfile user, FeatureSnapshot snapshot, IndexSlot slot) {
        // Prefer mean-pooling history title embeddings so query stays in the same space
        // as local_char_ngram / API / sentence-transformers indexes.
        double[] pooled = meanHistoryEmbeddings(user, slot);
        if (pooled != null) {
            return pooled;
        }
        String source = slot.source() == null ? "local_hash" : slot.source();
        String queryText = buildQueryText(user, snapshot);
        if ("local_char_ngram".equals(source)) {
            return charNgramEmbedText(queryText, slot.dimension());
        }
        if ("local_hash".equals(source)) {
            return hashEmbedText(queryText, slot.dimension());
        }
        // External encoders without history: cannot safely re-encode online.
        return null;
    }

    private double[] meanHistoryEmbeddings(UserProfile user, IndexSlot slot) {
        double[] acc = null;
        int count = 0;
        List<String> history = new ArrayList<>();
        if (user.sessionDramaIds() != null) {
            history.addAll(user.sessionDramaIds());
        }
        if (user.longTermDramaIds() != null) {
            history.addAll(user.longTermDramaIds());
        }
        for (String dramaId : history) {
            double[] vec = slot.embeddings().get(dramaId);
            if (vec == null) {
                continue;
            }
            if (acc == null) {
                acc = new double[vec.length];
            }
            if (vec.length != acc.length) {
                continue;
            }
            for (int i = 0; i < acc.length; i++) {
                acc[i] += vec[i];
            }
            count++;
        }
        if (acc == null || count == 0) {
            return null;
        }
        for (int i = 0; i < acc.length; i++) {
            acc[i] /= count;
        }
        return normalize(acc);
    }

    private String buildQueryText(UserProfile user, FeatureSnapshot snapshot) {
        StringBuilder sb = new StringBuilder();
        for (String genre : user.declaredGenres()) {
            if (sb.length() > 0) {
                sb.append(' ');
            }
            sb.append(genre);
        }
        appendDramaTitles(sb, user.sessionDramaIds(), snapshot);
        appendDramaTitles(sb, user.longTermDramaIds(), snapshot);
        if (sb.length() == 0) {
            sb.append("都市");
        }
        return sb.toString();
    }

    static double[] charNgramEmbedText(String text, int dim) {
        double[] vector = new double[dim];
        String normalized = text == null ? "" : text.replace('|', ' ').trim();
        if (normalized.isEmpty()) {
            normalized = "empty";
        }
        char[] chars = normalized.toCharArray();
        for (int n = 2; n <= 3; n++) {
            if (chars.length < n) {
                continue;
            }
            for (int i = 0; i <= chars.length - n; i++) {
                String gram = new String(chars, i, n);
                for (int salt = 0; salt < 2; salt++) {
                    int bucket = (int) Long.remainderUnsigned(fnv1a("ng:" + salt + ":" + gram), dim);
                    long signHash = fnv1a("ngsign:" + salt + ":" + gram);
                    double sign = (signHash & 1L) == 0L ? 1.0 : -1.0;
                    vector[bucket] += sign;
                }
            }
        }
        if (java.util.Arrays.stream(vector).allMatch(v -> v == 0.0)) {
            return hashEmbedText(normalized, dim);
        }
        return normalize(vector);
    }

    private void appendDramaTitles(StringBuilder sb, List<String> dramaIds, FeatureSnapshot snapshot) {
        for (String dramaId : dramaIds) {
            Drama drama = snapshot.dramas().get(dramaId);
            if (drama == null) {
                continue;
            }
            if (sb.length() > 0) {
                sb.append(' ');
            }
            sb.append(drama.title()).append('|').append(drama.genre());
        }
    }

    static double[] hashEmbedText(String text, int dim) {
        double[] vector = new double[dim];
        String normalized = text == null ? "" : text.replace('|', ' ').trim();
        String[] tokens = normalized.isEmpty() ? new String[] {"empty"} : normalized.split("\\s+");
        for (String token : tokens) {
            if (token.isBlank()) {
                continue;
            }
            for (int salt = 0; salt < 4; salt++) {
                int bucket = (int) Long.remainderUnsigned(fnv1a(salt + ":" + token), dim);
                long signHash = fnv1a("sign:" + salt + ":" + token);
                double sign = (signHash & 1L) == 0L ? 1.0 : -1.0;
                vector[bucket] += sign;
            }
        }
        return normalize(vector);
    }

    private static double[] normalize(double[] vector) {
        double norm = 0.0;
        for (double value : vector) {
            norm += value * value;
        }
        if (norm <= 0.0) {
            return vector;
        }
        double scale = 1.0 / Math.sqrt(norm);
        for (int i = 0; i < vector.length; i++) {
            vector[i] *= scale;
        }
        return vector;
    }

    private static double dot(double[] a, double[] b) {
        double sum = 0.0;
        int n = Math.min(a.length, b.length);
        for (int i = 0; i < n; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    private static long fnv1a(String value) {
        long hash = FNV_OFFSET;
        byte[] bytes = value.getBytes(StandardCharsets.UTF_8);
        for (byte b : bytes) {
            hash ^= (b & 0xFF);
            hash *= FNV_PRIME;
        }
        return hash;
    }

    private void markMissing(String reason) {
        this.ready = false;
        this.source = "missing";
        this.version = "none";
        this.dramaCount = 0;
        this.detail = reason;
        this.slots = Map.of();
        log.info("generative recall disabled: {}", reason);
    }
}
