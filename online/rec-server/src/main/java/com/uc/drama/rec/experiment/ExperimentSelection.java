package com.uc.drama.rec.experiment;

import java.util.Map;

/**
 * 模块：实验选择结果
 * 作用：请求命中的各层桶与下发参数。
 */
public record ExperimentSelection(
        String expBucket,
        Map<String, String> layerBuckets,
        Map<String, Double> rankWeights,
        Map<String, Integer> recallQuotas,
        Map<String, Object> params
) {
    public ExperimentSelection {
        layerBuckets = layerBuckets == null ? Map.of() : Map.copyOf(layerBuckets);
        rankWeights = rankWeights == null ? Map.of() : Map.copyOf(rankWeights);
        recallQuotas = recallQuotas == null ? Map.of() : Map.copyOf(recallQuotas);
        params = params == null ? Map.of() : Map.copyOf(params);
    }

    public boolean useDecisionModel() {
        Object value = params.get("use_decision_model");
        if (value instanceof Boolean flag) {
            return flag;
        }
        if (value instanceof String text) {
            return Boolean.parseBoolean(text.trim());
        }
        if (value instanceof Number number) {
            return number.intValue() != 0;
        }
        return false;
    }
}
