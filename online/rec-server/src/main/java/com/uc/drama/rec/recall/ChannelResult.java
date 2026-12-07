package com.uc.drama.rec.recall;

import java.util.List;

import com.uc.drama.rec.model.ScoredDrama;

/**
 * 模块：单路召回结果
 * 作用：一路召回的候选列表与延迟/错误信息。
 */
public record ChannelResult(String channel, List<ScoredDrama> items, long latencyMs) {
    public ChannelResult {
        items = List.copyOf(items);
    }
}
