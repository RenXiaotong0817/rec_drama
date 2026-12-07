package com.uc.drama.rec.recall;

import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import org.springframework.stereotype.Component;

import com.uc.drama.rec.model.Drama;
import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.ScoredDrama;
import com.uc.drama.rec.model.UserProfile;

/**
 * 模块：I2I 召回
 * 作用：基于用户长/短期序列，找同题材相关剧。
 */
@Component
public class I2iRecall implements RecallChannel {

    @Override
    public String name() {
        return "i2i";
    }

    @Override
    public List<ScoredDrama> recall(UserProfile user, FeatureSnapshot snapshot, int limit, String requestChannel) {
        Set<String> seeds = new HashSet<>();
        seeds.addAll(user.longTermDramaIds());
        seeds.addAll(user.sessionDramaIds());
        if (seeds.isEmpty()) {
            return List.of();
        }

        Set<String> seedGenres = new HashSet<>();
        for (String dramaId : seeds) {
            Drama drama = snapshot.dramas().get(dramaId);
            if (drama != null) {
                seedGenres.add(drama.genre());
            }
        }

        return snapshot.dramas().values().stream()
                .filter(drama -> !seeds.contains(drama.dramaId()))
                .filter(drama -> seedGenres.contains(drama.genre()))
                .map(drama -> new ScoredDrama(
                        drama.dramaId(),
                        0.50 + 0.30 * drama.heatPrior()
                                + 0.20 * snapshot.genreAffinity(user.userId(), drama.genre()),
                        name()))
                .sorted(Comparator.comparingDouble(ScoredDrama::score).reversed()
                        .thenComparing(ScoredDrama::dramaId))
                .limit(limit)
                .toList();
    }
}
