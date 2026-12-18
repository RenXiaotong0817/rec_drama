package com.uc.drama.rec.recall;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

import org.springframework.stereotype.Component;

import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.ScoredDrama;
import com.uc.drama.rec.model.UserProfile;

/**
 * 模块：向量召回
 * 作用：用用户向量在 HNSW/暴力索引上近邻检索剧。
 * 说明：优先 artifact 内 user_vectors；否则历史剧 item 向量均值；仅当索引维=题材空间时回退 GenreSpace。
 */
@Component
public class VectorRecall implements RecallChannel {

    private final VectorIndexHolder vectorIndexHolder;

    public VectorRecall(VectorIndexHolder vectorIndexHolder) {
        this.vectorIndexHolder = vectorIndexHolder;
    }

    @Override
    public String name() {
        return "vector";
    }

    @Override
    public List<ScoredDrama> recall(UserProfile user, FeatureSnapshot snapshot, int limit, String requestChannel) {
        if (!vectorIndexHolder.ready()) {
            return genreSpaceFallback(user, snapshot, limit);
        }
        double[] userVector = vectorIndexHolder.userVector(user.userId());
        if (userVector == null) {
            userVector = vectorIndexHolder.meanItemVectors(historyDramaIds(user), user.userId());
        }
        if (userVector == null) {
            if (vectorIndexHolder.dimension() == GenreSpace.GENRES.size() + 1) {
                return genreSpaceFallback(user, snapshot, limit);
            }
            return List.of();
        }
        List<ScoredDrama> indexed = vectorIndexHolder.search(
                userVector, limit, name(), user.userId());
        if (!indexed.isEmpty()) {
            return indexed;
        }
        if (vectorIndexHolder.dimension() == GenreSpace.GENRES.size() + 1) {
            return genreSpaceFallback(user, snapshot, limit);
        }
        return List.of();
    }

    private List<ScoredDrama> genreSpaceFallback(UserProfile user, FeatureSnapshot snapshot, int limit) {
        double[] userVector = GenreSpace.userVector(user, snapshot);
        if (java.util.Arrays.stream(userVector).allMatch(value -> value == 0.0)) {
            return List.of();
        }
        return snapshot.dramas().values().stream()
                .map(drama -> new ScoredDrama(
                        drama.dramaId(),
                        GenreSpace.cosine(userVector, GenreSpace.itemVector(drama)),
                        name()))
                .filter(scored -> scored.score() > 0.0)
                .sorted(Comparator.comparingDouble(ScoredDrama::score).reversed()
                        .thenComparing(ScoredDrama::dramaId))
                .limit(limit)
                .toList();
    }

    private static List<String> historyDramaIds(UserProfile user) {
        Set<String> ids = new LinkedHashSet<>();
        if (user.sessionDramaIds() != null) {
            ids.addAll(user.sessionDramaIds());
        }
        if (user.longTermDramaIds() != null) {
            ids.addAll(user.longTermDramaIds());
        }
        return new ArrayList<>(ids);
    }
}
