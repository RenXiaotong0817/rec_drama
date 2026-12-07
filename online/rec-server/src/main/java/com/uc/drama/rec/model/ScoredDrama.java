package com.uc.drama.rec.model;

/**
 * 模块：带分剧候选
 * 作用：召回通道输出的 drama_id + score。
 */
public record ScoredDrama(String dramaId, double score, String channel) {
}
