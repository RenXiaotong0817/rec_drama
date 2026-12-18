package com.uc.drama.rec.api;

import java.util.List;
import java.util.Map;

/**
 * 模块：推荐结果条目 DTO
 * 作用：响应里单条剧+集及分数。
 */
public record RecommendItem(
        String dramaId,
        String dramaTitle,
        String genre,
        String episodeId,
        int episodeNo,
        double score,
        List<String> recallTags,
        Map<String, Double> rankScores
) {
    public RecommendItem {
        recallTags = List.copyOf(recallTags);
        rankScores = Map.copyOf(rankScores);
    }
}
