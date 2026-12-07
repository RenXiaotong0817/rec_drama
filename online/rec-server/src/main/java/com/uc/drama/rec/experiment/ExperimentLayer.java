package com.uc.drama.rec.experiment;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 模块：实验层配置
 * 作用：一层实验的 salt、桶与参数。
 */
public record ExperimentLayer(String salt, Map<String, ExperimentBucket> buckets) {

    public ExperimentLayer {
        salt = salt == null || salt.isBlank() ? "default" : salt;
        buckets = buckets == null
                ? Map.of()
                : Collections.unmodifiableMap(new LinkedHashMap<>(buckets));
    }
}
