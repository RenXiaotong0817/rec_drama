package com.uc.drama.rec.recall;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 模块：多路召回汇总结果
 * 作用：承载各通道候选、耗时与超时原因。
 */
public record RecallResult(List<ChannelResult> channels, List<String> degradeReasons) {

    public RecallResult {
        channels = List.copyOf(channels);
        degradeReasons = List.copyOf(degradeReasons);
    }

    public Map<String, Integer> sizes() {
        Map<String, Integer> sizes = new LinkedHashMap<>();
        channels.forEach(result -> sizes.put(result.channel(), result.items().size()));
        return sizes;
    }

    public long maxLatencyMs() {
        return channels.stream().mapToLong(ChannelResult::latencyMs).max().orElse(0L);
    }
}
