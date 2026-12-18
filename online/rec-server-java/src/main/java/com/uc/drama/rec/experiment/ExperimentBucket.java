package com.uc.drama.rec.experiment;

import java.util.Map;

/**
 * 模块：实验桶定义
 * 作用：桶名、流量比例与参数载荷。
 */
public record ExperimentBucket(
        double traffic,
        Map<String, Double> weights,
        Map<String, Integer> quotas,
        Map<String, Object> params
) {
    public ExperimentBucket {
        traffic = traffic <= 0.0 ? 1.0 : traffic;
        weights = weights == null ? Map.of() : Map.copyOf(weights);
        quotas = quotas == null ? Map.of() : Map.copyOf(quotas);
        params = params == null ? Map.of() : Map.copyOf(params);
    }
}
