package com.uc.drama.rec.model;

import java.time.LocalDate;

/**
 * 模块：剧实体
 * 作用：剧级元数据与热度 prior。
 */
public record Drama(
        String dramaId,
        String title,
        String genre,
        String seriesStatus,
        LocalDate onlineTime,
        double heatPrior,
        int episodeCount,
        boolean isNew
) {
}
