package com.uc.drama.rec.model;

/**
 * 模块：集实体
 * 作用：集级元数据与所属剧关系。
 */
public record Episode(
        String episodeId,
        String dramaId,
        int epNo,
        long durationMs,
        String title
) {
}
