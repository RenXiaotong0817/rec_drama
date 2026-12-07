package com.uc.drama.rec.model;

import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * 模块：特征快照
 * 作用：一次请求可用的用户/剧/集/进度/题材亲和内存视图。
 */
public record FeatureSnapshot(
        Map<String, UserProfile> users,
        Map<String, Drama> dramas,
        Map<String, List<Episode>> episodesByDrama,
        Map<String, Map<String, Integer>> progressByUser,
        Map<String, Map<String, Double>> genreAffinityByUser,
        Instant loadedAt
) {
    public static FeatureSnapshot empty() {
        return new FeatureSnapshot(Map.of(), Map.of(), Map.of(), Map.of(), Map.of(), Instant.EPOCH);
    }

    public UserProfile userOrAnonymous(String userId) {
        return users.getOrDefault(userId, UserProfile.anonymous(userId));
    }

    public Optional<Drama> drama(String dramaId) {
        return Optional.ofNullable(dramas.get(dramaId));
    }

    public List<Episode> episodesOf(String dramaId) {
        return episodesByDrama.getOrDefault(dramaId, List.of());
    }

    public int progress(String userId, String dramaId) {
        return progressByUser.getOrDefault(userId, Map.of()).getOrDefault(dramaId, 0);
    }

    public Optional<Episode> nextEpisode(String userId, String dramaId) {
        List<Episode> episodes = episodesOf(dramaId);
        if (episodes.isEmpty()) {
            return Optional.empty();
        }
        int next = progress(userId, dramaId) + 1;
        return next > episodes.size() ? Optional.empty() : Optional.of(episodes.get(next - 1));
    }

    public double genreAffinity(String userId, String genre) {
        return genreAffinityByUser.getOrDefault(userId, Map.of()).getOrDefault(genre, 0.0);
    }

    public boolean hasUser(String userId) {
        return users.containsKey(userId);
    }

    public int userCount() {
        return users.size();
    }

    public int dramaCount() {
        return dramas.size();
    }

    public int episodeCount() {
        return episodesByDrama.values().stream().mapToInt(List::size).sum();
    }
}
