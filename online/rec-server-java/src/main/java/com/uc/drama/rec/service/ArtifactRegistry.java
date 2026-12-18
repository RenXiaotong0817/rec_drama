package com.uc.drama.rec.service;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.uc.drama.rec.config.RecProperties;
import com.uc.drama.rec.observe.InMemoryMetrics;

import jakarta.annotation.PostConstruct;

/**
 * 模块：Artifact 注册表
 * 作用：读取 artifacts/current（及灰度），加载/切换模型版本，支持 canary 流量。
 */
@Component
public class ArtifactRegistry {

    private static final Logger log = LoggerFactory.getLogger(ArtifactRegistry.class);
    private static final String CANARY_SALT = "canary_v1";

    private final RecProperties properties;
    private final ObjectMapper objectMapper;
    private final InMemoryMetrics metrics;

    private volatile String modelVersion = "mock-0.1.0";
    private volatile String indexVersion = "local-index";
    private volatile String canaryVersion = "";
    private volatile int canaryTraffic;
    private volatile JsonNode manifest;

    public ArtifactRegistry(RecProperties properties, ObjectMapper objectMapper, InMemoryMetrics metrics) {
        this.properties = properties;
        this.objectMapper = objectMapper;
        this.metrics = metrics;
    }

    @PostConstruct
    public void reload() {
        Path root = Path.of(properties.artifactsDir());
        Path current = root.resolve("current");
        if (!Files.isRegularFile(current)) {
            log.warn("artifact pointer not found path={} using {}", current.toAbsolutePath(), modelVersion);
            this.canaryVersion = "";
            this.canaryTraffic = 0;
            metrics.setArtifactVersions(modelVersion, "");
            return;
        }
        try {
            String version = Files.readString(current, StandardCharsets.UTF_8).trim();
            if (version.isEmpty()) {
                return;
            }
            JsonNode loadedManifest = readManifest(root.resolve(version).resolve("manifest.json"));
            String index = loadedManifest.path("index_version").asText("local-index");
            this.manifest = loadedManifest;
            this.modelVersion = version;
            this.indexVersion = index;

            String canary = readPointer(root.resolve("canary"));
            int traffic = readTraffic(root.resolve("canary_traffic"));
            if (canary.isEmpty() || traffic <= 0 || !Files.isDirectory(root.resolve(canary))) {
                this.canaryVersion = "";
                this.canaryTraffic = 0;
            } else {
                this.canaryVersion = canary;
                this.canaryTraffic = Math.min(100, traffic);
            }
            metrics.setArtifactVersions(modelVersion, canaryVersion);
            log.info("artifact registry loaded stable={} canary={} traffic={} index={}",
                    modelVersion, canaryVersion.isEmpty() ? "none" : canaryVersion, canaryTraffic, indexVersion);
        } catch (IOException e) {
            log.warn("failed to read artifact pointer path={}", current.toAbsolutePath(), e);
        }
    }

    public ArtifactAssignment assign(String userId) {
        if (canaryTraffic <= 0 || canaryVersion.isEmpty()) {
            return ArtifactAssignment.stable(modelVersion);
        }
        int bucket = Math.floorMod((userId + "|" + CANARY_SALT).hashCode(), 100);
        if (bucket < canaryTraffic) {
            return ArtifactAssignment.canary(canaryVersion);
        }
        return ArtifactAssignment.stable(modelVersion);
    }

    public String modelVersion() {
        return modelVersion;
    }

    public String stableVersion() {
        return modelVersion;
    }

    public String canaryVersion() {
        return canaryVersion;
    }

    public int canaryTraffic() {
        return canaryTraffic;
    }

    public String indexVersion() {
        return indexVersion;
    }

    public Map<String, Object> versionInfo() {
        JsonNode build = manifest == null ? null : manifest.path("build");
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("service", "rec-server");
        result.put("artifact_version", modelVersion);
        result.put("index_version", indexVersion);
        result.put("git_sha", build == null ? "unknown" : build.path("git_sha").asText("unknown"));
        result.put("build_id", build == null ? "unknown" : build.path("build_id").asText("unknown"));
        result.put("config_version", "local-v1");
        result.put(
                "data_manifest_sha256",
                build == null ? null : build.path("data_manifest_sha256").asText(null));
        result.put("stable_version", modelVersion);
        result.put("canary_version", canaryVersion.isEmpty() ? null : canaryVersion);
        result.put("canary_traffic", canaryTraffic);
        return result;
    }

    private String readPointer(Path path) throws IOException {
        if (!Files.isRegularFile(path)) {
            return "";
        }
        return Files.readString(path, StandardCharsets.UTF_8).trim();
    }

    private int readTraffic(Path path) throws IOException {
        if (!Files.isRegularFile(path)) {
            return 0;
        }
        String raw = Files.readString(path, StandardCharsets.UTF_8).trim();
        if (raw.isEmpty()) {
            return 0;
        }
        try {
            return Math.max(0, Integer.parseInt(raw));
        } catch (NumberFormatException e) {
            log.warn("invalid canary_traffic value: {}", raw);
            return 0;
        }
    }

    private JsonNode readManifest(Path path) {
        if (!Files.isRegularFile(path)) {
            return objectMapper.createObjectNode();
        }
        try {
            return objectMapper.readTree(path.toFile());
        } catch (IOException e) {
            log.warn("failed to read artifact manifest path={}", path.toAbsolutePath(), e);
            return objectMapper.createObjectNode();
        }
    }
}
