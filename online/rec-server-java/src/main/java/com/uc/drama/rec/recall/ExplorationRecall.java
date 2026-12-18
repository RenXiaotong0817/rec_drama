package com.uc.drama.rec.recall;

import java.util.Comparator;
import java.util.List;

import org.springframework.stereotype.Component;

import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.ScoredDrama;
import com.uc.drama.rec.model.UserProfile;

/**
 * 模块：探索召回
 * 作用：偏新剧/低曝光候选，用于探索与冷启覆盖。
 */
@Component
public class ExplorationRecall implements RecallChannel {

    @Override
    public String name() {
        return "exploration";
    }

    @Override
    public List<ScoredDrama> recall(UserProfile user, FeatureSnapshot snapshot, int limit, String requestChannel) {
        return snapshot.dramas().values().stream()
                .filter(drama -> drama.isNew())
                .map(drama -> new ScoredDrama(
                        drama.dramaId(),
                        0.45 + 0.25 * (1.0 - drama.heatPrior())
                                + 0.30 * snapshot.genreAffinity(user.userId(), drama.genre()),
                        name()))
                .sorted(Comparator.comparingDouble(ScoredDrama::score).reversed()
                        .thenComparing(ScoredDrama::dramaId))
                .limit(limit)
                .toList();
    }
}
