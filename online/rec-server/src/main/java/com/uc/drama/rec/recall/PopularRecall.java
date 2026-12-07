package com.uc.drama.rec.recall;

import java.util.Comparator;
import java.util.List;

import org.springframework.stereotype.Component;

import com.uc.drama.rec.model.Drama;
import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.ScoredDrama;
import com.uc.drama.rec.model.UserProfile;

/**
 * 模块：热门召回
 * 作用：按剧热度 prior 出候选，作保底通道。
 */
@Component
public class PopularRecall implements RecallChannel {

    @Override
    public String name() {
        return "popular";
    }

    @Override
    public List<ScoredDrama> recall(UserProfile user, FeatureSnapshot snapshot, int limit, String requestChannel) {
        return snapshot.dramas().values().stream()
                .sorted(Comparator.comparingDouble(Drama::heatPrior).reversed()
                        .thenComparing(Drama::dramaId))
                .limit(limit)
                .map(drama -> new ScoredDrama(drama.dramaId(), drama.heatPrior(), name()))
                .toList();
    }
}
