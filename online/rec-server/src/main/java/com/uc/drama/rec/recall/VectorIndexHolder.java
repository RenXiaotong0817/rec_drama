package com.uc.drama.rec.recall;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.uc.drama.rec.config.RecProperties;
import com.uc.drama.rec.feature.FeatureCache;
import com.uc.drama.rec.model.ScoredDrama;
import com.uc.drama.rec.service.ArtifactAssignment;
import com.uc.drama.rec.service.ArtifactRegistry;

import jakarta.annotation.PostConstruct;

/**
 * 模块：向量索引持有者
 * 作用：加载并切换 stable/canary 的 HNSW 或暴力索引，供 VectorRecall 查询。
 */
@Component
public class VectorIndexHolder {

    private static final Logger log = LoggerFactory.getLogger(VectorIndexHolder.class);

    private final RecProperties properties;
    private final ObjectMapper objectMapper;
    private final FeatureCache featureCache;
    private final ArtifactRegistry artifactRegistry;

    private volatile boolean ready;
    private volatile boolean fallback;
    private volatile String indexType = "genre_space";
    private volatile String indexVersion = "none";
    private volatile String detail = "not_loaded";
    private volatile int dimension;
    private volatile String activeStableVersion = "";
    private volatile Map<String, IndexSlot> slots = Map.of();

    public VectorIndexHolder(
            RecProperties properties,
            ObjectMapper objectMapper,
            FeatureCache featureCache,
            ArtifactRegistry artifactRegistry) {
        this.properties = properties;
        this.objectMapper = objectMapper;
        this.featureCache = featureCache;
        this.artifactRegistry = artifactRegistry;
    }

    private record IndexSlot(
            String indexType,
            String indexVersion,
            int dimension,
            HnswIndex hnswIndex,
            BruteForceIndex bruteIndex,
            Map<String, double[]> itemVectors,
            Map<String, double[]> userVectors,
            String vectorSource) {

        // genre one-hot vectors only have meaningful similarity when it is positive;
        // learned embeddings (two_tower) are signed, so their worst hits still rank.
        boolean dropNonPositiveScores() {
            return "genre_onehot".equals(vectorSource);
        }
    }

    @PostConstruct
    public void reload() {
        load();
    }

    public synchronized void load() {
        featureCache.clear();
        Path root = Path.of(properties.artifactsDir());
        String stable = artifactRegistry.stableVersion();
        Map<String, IndexSlot> loaded = new LinkedHashMap<>();
        try {
            IndexSlot stableSlot = loadSlot(root, stable);
            if (stableSlot == null) {
                markMissing("no vector index in artifact " + stable);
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
            this.fallback = false;
            this.indexType = stableSlot.indexType();
            this.indexVersion = stableSlot.indexVersion();
            this.dimension = stableSlot.dimension();
            this.detail = "loaded vector index versions=" + loaded.keySet();
            log.info("vector index loaded versions={} primary={} type={}",
                    loaded.keySet(), stable, indexType);
        } catch (IOException | RuntimeException e) {
            markFallback("failed to load vector index", e);
        }
    }

    public boolean ready() {
        return ready;
    }

    public boolean fallback() {
        return fallback;
    }

    public String indexType() {
        return indexType;
    }

    public String indexVersion() {
        return indexVersion;
    }

    public String detail() {
        return detail;
    }

    public int dimension() {
        return dimension;
    }

    public List<ScoredDrama> search(double[] query, int topK, String channel) {
        return search(query, topK, channel, null);
    }

    public List<ScoredDrama> search(double[] query, int topK, String channel, String userId) {
        if (!ready || query == null) {
            return List.of();
        }
        ArtifactAssignment assignment = userId == null
                ? ArtifactAssignment.stable(activeStableVersion)
                : artifactRegistry.assign(userId);
        IndexSlot slot = slotFor(assignment.version());
        if (slot == null) {
            return List.of();
        }
        if (query.length != slot.dimension()) {
            return List.of();
        }
        String cacheKey = "vec:" + assignment.version() + ":" + topK + ":" + hashQuery(query);
        java.util.Optional<List<ScoredDrama>> cached = featureCache.get(cacheKey);
        if (cached.isPresent()) {
            return cached.get();
        }
        List<BruteForceIndex.Hit> hits;
        if ("hnsw".equals(slot.indexType()) && slot.hnswIndex() != null) {
            hits = slot.hnswIndex().search(query, topK);
        } else if (slot.bruteIndex() != null) {
            hits = slot.bruteIndex().search(query, topK);
        } else {
            return List.of();
        }
        List<ScoredDrama> scored = hits.stream()
                .filter(hit -> !slot.dropNonPositiveScores() || hit.score() > 0.0)
                .map(hit -> new ScoredDrama(hit.id(), hit.score(), channel))
                .collect(Collectors.toList());
        featureCache.put(cacheKey, scored);
        return scored;
    }

    public double[] userVector(String userId) {
        if (!ready || userId == null) {
            return null;
        }
        IndexSlot slot = slotFor(artifactRegistry.assign(userId).version());
        if (slot == null || slot.userVectors().isEmpty()) {
            return null;
        }
        return slot.userVectors().get(userId);
    }

    public double[] meanItemVectors(Iterable<String> dramaIds, String userId) {
        if (!ready || dramaIds == null) {
            return null;
        }
        IndexSlot slot = userId == null
                ? slotFor(activeStableVersion)
                : slotFor(artifactRegistry.assign(userId).version());
        if (slot == null || slot.itemVectors().isEmpty()) {
            return null;
        }
        double[] acc = null;
        int count = 0;
        for (String dramaId : dramaIds) {
            double[] vec = slot.itemVectors().get(dramaId);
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
        return BruteForceIndex.normalize(acc);
    }

    private IndexSlot slotFor(String version) {
        if (version != null && slots.containsKey(version)) {
            return slots.get(version);
        }
        return slots.get(activeStableVersion);
    }

    private IndexSlot loadSlot(Path root, String version) throws IOException {
        if (version == null || version.isBlank() || "mock-0.1.0".equals(version)) {
            return null;
        }
        Path versionDir = root.resolve(version);
        Path hnswPath = versionDir.resolve("hnsw_index.json");
        Path vectorsPath = versionDir.resolve("item_vectors.json");
        Map<String, double[]> userVectors = readIdVectors(versionDir.resolve("user_vectors.json"));
        String vectorSource = readVectorSource(versionDir.resolve("index_manifest.json"));
        if (Files.isRegularFile(hnswPath)) {
            return loadHnsw(hnswPath, userVectors, vectorSource);
        }
        if (Files.isRegularFile(vectorsPath)) {
            return loadBruteFromVectors(
                    vectorsPath, "local-brute-" + version, userVectors, vectorSource);
        }
        return null;
    }

    private String readVectorSource(Path path) throws IOException {
        if (!Files.isRegularFile(path)) {
            return "genre_onehot";
        }
        JsonNode node = objectMapper.readTree(path.toFile());
        String source = node.path("vector_source").asText("");
        return source.isBlank() ? "genre_onehot" : source;
    }

    private Map<String, double[]> readIdVectors(Path path) throws IOException {
        if (!Files.isRegularFile(path)) {
            return Map.of();
        }
        JsonNode node = objectMapper.readTree(path.toFile());
        Map<String, double[]> vectors = new LinkedHashMap<>();
        node.fields().forEachRemaining(entry ->
                vectors.put(entry.getKey(), BruteForceIndex.normalize(readVector(entry.getValue()))));
        return Map.copyOf(vectors);
    }

    private IndexSlot loadHnsw(
            Path path, Map<String, double[]> userVectors, String vectorSource) throws IOException {
        JsonNode node = objectMapper.readTree(path.toFile());
        if (!"hnsw_v1".equals(node.path("format").asText())) {
            throw new IllegalStateException("unsupported hnsw format");
        }
        List<String> ids = new ArrayList<>();
        for (JsonNode idNode : node.path("ids")) {
            ids.add(idNode.asText());
        }
        double[][] vectors = readVectors(node.path("vectors"), ids.size());
        int[][] graph = readGraph(node.path("graph"), ids.size());
        int efSearch = node.path("ef_search").asInt(32);
        String declaredType = node.path("index_type").asText("hnsw");
        int dim = node.path("dimension").asInt(vectors.length == 0 ? 0 : vectors[0].length);
        String version = node.path("index_version").asText("unknown");
        HnswIndex hnsw = new HnswIndex(ids, vectors, graph, efSearch);
        BruteForceIndex brute = new BruteForceIndex(ids, vectors);
        String type = "brute".equals(declaredType) ? "brute" : "hnsw";
        Map<String, double[]> itemVectors = new LinkedHashMap<>();
        for (int i = 0; i < ids.size(); i++) {
            itemVectors.put(ids.get(i), vectors[i]);
        }
        return new IndexSlot(
                type,
                version,
                dim,
                hnsw,
                brute,
                Map.copyOf(itemVectors),
                userVectors,
                vectorSource);
    }

    private IndexSlot loadBruteFromVectors(
            Path path,
            String version,
            Map<String, double[]> userVectors,
            String vectorSource) throws IOException {
        JsonNode node = objectMapper.readTree(path.toFile());
        List<String> ids = new ArrayList<>();
        node.fieldNames().forEachRemaining(ids::add);
        ids.sort(String::compareTo);
        double[][] vectors = new double[ids.size()][];
        Map<String, double[]> itemVectors = new LinkedHashMap<>();
        for (int i = 0; i < ids.size(); i++) {
            vectors[i] = BruteForceIndex.normalize(readVector(node.get(ids.get(i))));
            itemVectors.put(ids.get(i), vectors[i]);
        }
        int dim = vectors.length == 0 ? 0 : vectors[0].length;
        return new IndexSlot(
                "brute",
                version,
                dim,
                null,
                new BruteForceIndex(ids, vectors),
                Map.copyOf(itemVectors),
                userVectors,
                vectorSource);
    }

    private static double[][] readVectors(JsonNode node, int expected) {
        if (!node.isArray() || node.size() != expected) {
            throw new IllegalStateException("hnsw vectors size mismatch");
        }
        double[][] vectors = new double[expected][];
        for (int i = 0; i < expected; i++) {
            vectors[i] = readVector(node.get(i));
        }
        return vectors;
    }

    private static double[] readVector(JsonNode node) {
        if (node == null || !node.isArray()) {
            throw new IllegalStateException("vector must be an array");
        }
        double[] values = new double[node.size()];
        for (int i = 0; i < node.size(); i++) {
            values[i] = node.get(i).asDouble();
        }
        return values;
    }

    private static int[][] readGraph(JsonNode node, int expected) {
        if (!node.isArray() || node.size() != expected) {
            throw new IllegalStateException("hnsw graph size mismatch");
        }
        int[][] graph = new int[expected][];
        for (int i = 0; i < expected; i++) {
            JsonNode neighbors = node.get(i);
            int[] edges = new int[neighbors.size()];
            for (int j = 0; j < neighbors.size(); j++) {
                edges[j] = neighbors.get(j).asInt();
            }
            graph[i] = edges;
        }
        return graph;
    }

    private void markMissing(String reason) {
        this.ready = false;
        this.fallback = false;
        this.indexType = "genre_space";
        this.indexVersion = "none";
        this.detail = reason;
        this.slots = Map.of();
        log.info("vector index disabled: {}", reason);
    }

    private void markFallback(String reason, Exception cause) {
        this.ready = false;
        this.fallback = true;
        this.indexType = "genre_space";
        this.indexVersion = "none";
        this.detail = reason + ": " + cause.getMessage();
        this.slots = Map.of();
        log.warn("vector index fallback: {} ({})", reason, cause.toString());
    }

    private static String hashQuery(double[] query) {
        long hash = 1469598103934665603L;
        for (double value : query) {
            hash ^= Double.doubleToLongBits(value);
            hash *= 1099511628211L;
        }
        return Long.toUnsignedString(hash);
    }
}
