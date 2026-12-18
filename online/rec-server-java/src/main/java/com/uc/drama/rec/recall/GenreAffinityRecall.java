package com.uc.drama.rec.recall;

import java.util.Comparator;
import java.util.List;

import org.springframework.stereotype.Component;

import com.uc.drama.rec.model.Drama;
import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.ScoredDrama;
import com.uc.drama.rec.model.UserProfile;

/**
 * 模块：题材偏好召回
 * 作用：按用户题材亲和度取同题材剧。
 */
@Component
public class GenreAffinityRecall implements RecallChannel {

    @Override
    public String name() {
        return "genre";
    }

    @Override
    public List<ScoredDrama> recall(UserProfile user, FeatureSnapshot snapshot, int limit, String requestChannel) {
        return snapshot.dramas().values().stream()
                .map(drama -> new ScoredDrama(
                        drama.dramaId(),
                        0.70 * snapshot.genreAffinity(user.userId(), drama.genre()) + 0.30 * drama.heatPrior(),
                        name()))
                .filter(scored -> scored.score() > 0.0)
                .sorted(Comparator.comparingDouble(ScoredDrama::score).reversed()
                        .thenComparing(ScoredDrama::dramaId))
                .limit(limit)
                .toList();
    }
}
