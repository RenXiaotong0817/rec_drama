package com.uc.drama.rec.api;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RestController;

import com.uc.drama.rec.observe.MetricsFacade;

/**
 * 模块：Prometheus 指标接口
 * 作用：GET /metrics，输出 text exposition 格式。
 */
@RestController
public class PrometheusMetricsController {

    private final MetricsFacade metrics;

    public PrometheusMetricsController(MetricsFacade metrics) {
        this.metrics = metrics;
    }

    @GetMapping(value = "/metrics", produces = "text/plain; version=0.0.4; charset=utf-8")
    public String metrics() {
        return metrics.prometheusText();
    }
}
