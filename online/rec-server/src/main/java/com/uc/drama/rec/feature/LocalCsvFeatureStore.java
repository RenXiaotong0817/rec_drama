package com.uc.drama.rec.feature;

import java.io.IOException;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.time.LocalDate;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVRecord;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import com.uc.drama.rec.config.RecProperties;
import com.uc.drama.rec.model.Drama;
import com.uc.drama.rec.model.Episode;
import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.UserProfile;

import jakarta.annotation.PostConstruct;

/**
 * 模块：本地 CSV 特征仓
 * 作用：从 data/seed 加载用户/剧/集/历史，组装 FeatureSnapshot。
 * 说明：本地模式主数据源；生产可换成 Redis/特征服务。
 */
@Component
public class LocalCsvFeatureStore {

    private static final Logger log = LoggerFactory.getLogger(LocalCsvFeatureStore.class);

    private final RecProperties properties;
    private volatile FeatureSnapshot snapshot = FeatureSnapshot.empty();

    public LocalCsvFeatureStore(RecProperties properties) {
        this.properties = properties;
    }

    @PostConstruct
    public void reload() {
        Path dataDir = resolveDataDir();
        try {
            FeatureSnapshot loaded = load(dataDir);
            this.snapshot = loaded;
            log.info("feature store loaded data_dir={} users={} dramas={} episodes={}",
                    dataDir, loaded.userCount(), loaded.dramaCount(), loaded.episodeCount());
        } catch (IOException e) {
            throw new IllegalStateException(
                    "failed to load local feature store from " + dataDir
                            + "; run `python3 scripts/generate_seed.py` first", e);
        }
    }

    public FeatureSnapshot snapshot() {
        return snapshot;
    }

    private Path resolveDataDir() {
        Path configured = Path.of(properties.dataDir());
        if (Files.isDirectory(configured)) {
            return configured;
        }
        Path fallback = Path.of("data", "seed");
        if (Files.isDirectory(fallback)) {
            return fallback;
        }
        throw new IllegalStateException("data dir not found: " + configured.toAbsolutePath());
    }

    private FeatureSnapshot load(Path dataDir) throws IOException {
        Map<String, UserProfile> users = loadUsers(dataDir.resolve("users.csv"));
        Map<String, Drama> dramas = loadDramas(dataDir.resolve("dramas.csv"));
        Map<String, List<Episode>> episodesByDrama = loadEpisodes(dataDir.resolve("episodes.csv"));
        Map<String, Map<String, Integer>> progress = loadProgress(dataDir.resolve("history.csv"));
        Map<String, Map<String, Double>> affinity = buildAffinity(users, dramas, progress);

        Map<String, List<Episode>> immutableEpisodes = new HashMap<>();
        episodesByDrama.forEach((key, value) -> immutableEpisodes.put(key, List.copyOf(value)));

        return new FeatureSnapshot(
                Map.copyOf(users),
                Map.copyOf(dramas),
                Map.copyOf(immutableEpisodes),
                Map.copyOf(progress),
                Map.copyOf(affinity),
                Instant.now());
    }

    private Map<String, UserProfile> loadUsers(Path path) throws IOException {
        Map<String, UserProfile> users = new LinkedHashMap<>();
        for (Map<String, String> row : readRows(path)) {
            String userId = row.get("user_id");
            users.put(userId, new UserProfile(
                    userId,
                    row.get("gender"),
                    row.get("age_bucket"),
                    row.get("city_level"),
                    parseList(row.get("declared_genres")),
                    parseList(row.get("news_interest_tags")),
                    parseInt(row.get("active_days_1d")),
                    parseInt(row.get("active_days_7d")),
                    parseInt(row.get("active_days_30d")),
                    parseDouble(row.get("follow_rate")),
                    parseList(row.get("long_term_drama_ids")),
                    parseList(row.get("session_drama_ids"))));
        }
        return users;
    }

    private Map<String, Drama> loadDramas(Path path) throws IOException {
        Map<String, Drama> dramas = new LinkedHashMap<>();
        for (Map<String, String> row : readRows(path)) {
            String dramaId = row.get("drama_id");
            dramas.put(dramaId, new Drama(
                    dramaId,
                    row.get("title"),
                    row.get("genre"),
                    row.get("series_status"),
                    LocalDate.parse(row.get("online_time")),
                    parseDouble(row.get("heat_prior")),
                    parseInt(row.get("episode_count")),
                    parseInt(row.get("is_new")) == 1));
        }
        return dramas;
    }

    private Map<String, List<Episode>> loadEpisodes(Path path) throws IOException {
        Map<String, List<Episode>> byDrama = new LinkedHashMap<>();
        for (Map<String, String> row : readRows(path)) {
            Episode episode = new Episode(
                    row.get("episode_id"),
                    row.get("drama_id"),
                    parseInt(row.get("ep_no")),
                    parseLong(row.get("duration_ms")),
                    row.get("title"));
            byDrama.computeIfAbsent(episode.dramaId(), ignored -> new ArrayList<>()).add(episode);
        }
        byDrama.values().forEach(list -> list.sort(Comparator.comparingInt(Episode::epNo)));
        return byDrama;
    }

    private Map<String, Map<String, Integer>> loadProgress(Path path) throws IOException {
        Map<String, Map<String, Integer>> progress = new HashMap<>();
        for (Map<String, String> row : readRows(path)) {
            progress.computeIfAbsent(row.get("user_id"), ignored -> new HashMap<>())
                    .merge(row.get("drama_id"), parseInt(row.get("progress_ep")), Math::max);
        }
        return progress;
    }

    private Map<String, Map<String, Double>> buildAffinity(
            Map<String, UserProfile> users,
            Map<String, Drama> dramas,
            Map<String, Map<String, Integer>> progress) {
        Map<String, Map<String, Double>> result = new HashMap<>();
        for (UserProfile user : users.values()) {
            Map<String, Double> weights = new HashMap<>();
            for (String genre : user.declaredGenres()) {
                weights.merge(genre, 1.0, Double::sum);
            }
            for (String dramaId : user.longTermDramaIds()) {
                Drama drama = dramas.get(dramaId);
                if (drama != null) {
                    weights.merge(drama.genre(), 0.55, Double::sum);
                }
            }
            for (String dramaId : user.sessionDramaIds()) {
                Drama drama = dramas.get(dramaId);
                if (drama != null) {
                    weights.merge(drama.genre(), 0.8, Double::sum);
                }
            }
            progress.getOrDefault(user.userId(), Map.of()).forEach((dramaId, ignored) -> {
                Drama drama = dramas.get(dramaId);
                if (drama != null) {
                    weights.merge(drama.genre(), 0.25, Double::sum);
                }
            });
            double max = weights.values().stream().mapToDouble(Double::doubleValue).max().orElse(1.0);
            weights.replaceAll((genre, value) -> Math.min(1.0, value / max));
            result.put(user.userId(), Map.copyOf(weights));
        }
        return result;
    }

    private List<Map<String, String>> readRows(Path path) throws IOException {
        if (!Files.isRegularFile(path)) {
            throw new IOException("missing csv: " + path.toAbsolutePath());
        }
        List<Map<String, String>> rows = new ArrayList<>();
        CSVFormat format = CSVFormat.DEFAULT.builder()
                .setHeader()
                .setSkipHeaderRecord(true)
                .setIgnoreEmptyLines(true)
                .build();
        try (Reader reader = Files.newBufferedReader(path, StandardCharsets.UTF_8);
             CSVParser parser = format.parse(reader)) {
            for (CSVRecord record : parser) {
                rows.add(record.toMap());
            }
        }
        return rows;
    }

    private List<String> parseList(String value) {
        if (value == null || value.isBlank()) {
            return List.of();
        }
        List<String> result = new ArrayList<>();
        for (String part : value.split("\\|")) {
            if (!part.isBlank()) {
                result.add(part.trim());
            }
        }
        return result;
    }

    private int parseInt(String value) {
        return value == null || value.isBlank() ? 0 : Integer.parseInt(value.trim());
    }

    private long parseLong(String value) {
        return value == null || value.isBlank() ? 0L : Long.parseLong(value.trim());
    }

    private double parseDouble(String value) {
        return value == null || value.isBlank() ? 0.0 : Double.parseDouble(value.trim());
    }
}
