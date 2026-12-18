package com.uc.drama.rec.experiment;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 模块：实验总配置
 * 作用：YAML 反序列化后的多层实验定义。
 */
public record ExperimentConfig(String version, Map<String, ExperimentLayer> layers) {

    public ExperimentConfig {
        version = version == null ? "unknown" : version;
        layers = layers == null
                ? Map.of()
                : Collections.unmodifiableMap(new LinkedHashMap<>(layers));
    }
}
