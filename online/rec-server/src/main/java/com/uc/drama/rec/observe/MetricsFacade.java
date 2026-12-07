package com.uc.drama.rec.observe;

import java.util.Map;

/**
 * 模块：指标门面
 * 作用：记录请求延迟/降级/空结果，并输出 JSON 或 Prometheus 文本。
 */
public interface MetricsFacade {

    void record(long latencyMs, boolean degraded, boolean empty);

    void record(long latencyMs, boolean degraded, boolean empty, String channel, String bucket);

    Map<String, Object> snapshot();

    String prometheusText();
}
