package com.uc.drama.rec.recall;

import java.util.Comparator;
import java.util.List;

import org.springframework.stereotype.Component;

import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.ScoredDrama;
import com.uc.drama.rec.model.UserProfile;

/**
 * 模块：向量召回
 * 作用：用用户兴趣向量在 HNSW/暴力索引上近邻检索剧。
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
        double[] userVector = GenreSpace.userVector(user, snapshot);
        if (java.util.Arrays.stream(userVector).allMatch(value -> value == 0.0)) {
            return List.of();
        }
        if (vectorIndexHolder.ready()) {
            List<ScoredDrama> indexed = vectorIndexHolder.search(
                    userVector, limit, name(), user.userId());
            if (!indexed.isEmpty()) {
                return indexed;
            }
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
}
