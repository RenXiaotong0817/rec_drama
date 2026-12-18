package com.uc.drama.rec.api;

import java.util.Map;

/**
 * 模块：调试信息 DTO
 * 作用：召回规模、阶段耗时、融合权重等。
 */
public record DebugInfo(
        long latencyMs,
        Map<String, Integer> recallSizes,
        long recallMaxLatencyMs,
        long prerankMs,
        long rankMs,
        long rerankMs,
        Map<String, Double> rankWeights,
        String experimentVersion,
        int totalTimeoutMs
) {
    public DebugInfo {
        recallSizes = Map.copyOf(recallSizes);
        rankWeights = Map.copyOf(rankWeights);
    }
}
