package com.uc.drama.rec.api;

import java.util.Map;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import com.uc.drama.rec.observe.MetricsFacade;
import com.uc.drama.rec.service.RecommendationService;

/**
 * 模块：推荐 HTTP 接口
 * 作用：对外提供 POST /api/v1/recommend。
 */
@RestController
@RequestMapping("/api/v1")
public class RecommendController {

    private final RecommendationService recommendationService;
    private final MetricsFacade metrics;

    public RecommendController(RecommendationService recommendationService, MetricsFacade metrics) {
        this.recommendationService = recommendationService;
        this.metrics = metrics;
    }

    @PostMapping("/recommend")
    public RecommendResponse recommend(@RequestBody RecommendRequest request) {
        return recommendationService.recommend(request);
    }

    @GetMapping("/metrics")
    public Map<String, Object> metrics() {
        return metrics.snapshot();
    }
}
