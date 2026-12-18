package com.uc.drama.rec.api;

import java.util.List;
import java.util.Map;

/**
 * 模块：推荐响应 DTO
 * 作用：items、实验桶、model_version、降级信息。
 */
public record RecommendResponse(
        String traceId,
        String expBucket,
        Map<String, String> expBuckets,
        String modelVersion,
        String artifactRole,
        List<RecommendItem> items,
        boolean degradeFlag,
        List<String> degradeReasons,
        DebugInfo debug
) {
    public RecommendResponse {
        expBuckets = expBuckets == null ? Map.of() : Map.copyOf(expBuckets);
        items = List.copyOf(items);
        degradeReasons = List.copyOf(degradeReasons);
    }
}
