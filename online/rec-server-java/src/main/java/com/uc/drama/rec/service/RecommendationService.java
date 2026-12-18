package com.uc.drama.rec.service;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

import com.uc.drama.rec.api.DebugInfo;
import com.uc.drama.rec.api.RecommendItem;
import com.uc.drama.rec.api.RecommendRequest;
import com.uc.drama.rec.api.RecommendResponse;
import com.uc.drama.rec.config.RecProperties;
import com.uc.drama.rec.experiment.ExperimentSelection;
import com.uc.drama.rec.experiment.ExperimentService;
import com.uc.drama.rec.feature.LocalCsvFeatureStore;
import com.uc.drama.rec.model.Candidate;
import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.ScoredDrama;
import com.uc.drama.rec.model.UserProfile;
import com.uc.drama.rec.observe.MetricsFacade;
import com.uc.drama.rec.prerank.PrerankService;
import com.uc.drama.rec.rank.RankService;
import com.uc.drama.rec.recall.ChannelResult;
import com.uc.drama.rec.recall.PopularRecall;
import com.uc.drama.rec.recall.RecallOrchestrator;
import com.uc.drama.rec.recall.RecallResult;
import com.uc.drama.rec.rerank.RerankService;

/**
 * 模块：推荐主链路编排
 * 作用：串联 实验 → 特征 → 召回 → 粗排 → 精排 → 重排，组装 RecommendResponse。
 * 说明：单路失败走降级，不拖垮整次请求。
 */
@Service
public class RecommendationService {

    private static final Logger log = LoggerFactory.getLogger(RecommendationService.class);

    private final LocalCsvFeatureStore featureStore;
    private final ExperimentService experimentService;
    private final RecallOrchestrator recallOrchestrator;
    private final PopularRecall popularRecall;
    private final PrerankService prerankService;
    private final RankService rankService;
    private final RerankService rerankService;
    private final ArtifactRegistry artifactRegistry;
    private final MetricsFacade metrics;
    private final RecProperties properties;

    public RecommendationService(
            LocalCsvFeatureStore featureStore,
            ExperimentService experimentService,
            RecallOrchestrator recallOrchestrator,
            PopularRecall popularRecall,
            PrerankService prerankService,
            RankService rankService,
            RerankService rerankService,
            ArtifactRegistry artifactRegistry,
            MetricsFacade metrics,
            RecProperties properties) {
        this.featureStore = featureStore;
        this.experimentService = experimentService;
        this.recallOrchestrator = recallOrchestrator;
        this.popularRecall = popularRecall;
        this.prerankService = prerankService;
        this.rankService = rankService;
        this.rerankService = rerankService;
        this.artifactRegistry = artifactRegistry;
        this.metrics = metrics;
        this.properties = properties;
    }

    public RecommendResponse recommend(RecommendRequest request) {
        long start = System.nanoTime();
        String traceId = UUID.randomUUID().toString().replace("-", "");
        String userId = normalizeUserId(request.userId());
        String channel = request.channel() == null || request.channel().isBlank() ? "feed" : request.channel();
        int limit = clampLimit(request.limit());

        FeatureSnapshot snapshot = featureStore.snapshot();
        UserProfile user = snapshot.userOrAnonymous(userId);
        ExperimentSelection experiment = experimentService.select(userId);

        List<String> degradeReasons = new ArrayList<>();
        if (!snapshot.hasUser(userId)) {
            degradeReasons.add("user_profile_miss");
        }
        if (rankService.modelFallback()) {
            degradeReasons.add("rank_model_fallback");
        }

        long recallStart = System.nanoTime();
        RecallResult recall = recallOrchestrator.recall(
                user, snapshot, experiment.recallQuotas(), channel);
        degradeReasons.addAll(recall.degradeReasons());
        long recallDone = System.nanoTime();

        List<Candidate> candidates = prerankService.build(recall.channels(), user, snapshot);
        long prerankDone = System.nanoTime();

        if (candidates.isEmpty()) {
            degradeReasons.add("empty_after_prerank");
            RecallResult fallback = popularFallback(user, snapshot, channel);
            candidates = prerankService.build(fallback.channels(), user, snapshot);
            recall = new RecallResult(
                    concat(recall.channels(), fallback.channels()),
                    concat(recall.degradeReasons(), fallback.degradeReasons()));
        }

        List<Candidate> ranked = rankService.rank(
                candidates, user, snapshot, experiment.rankWeights(), channel,
                experiment.useDecisionModel());
        long rankDone = System.nanoTime();
        List<Candidate> finalCandidates = rerankService.rerank(ranked, limit);
        long rerankDone = System.nanoTime();

        if (finalCandidates.isEmpty()) {
            degradeReasons.add("empty_after_rerank");
        }

        List<RecommendItem> items = finalCandidates.stream().map(this::toItem).toList();
        long totalLatencyMs = (System.nanoTime() - start) / 1_000_000L;
        boolean degraded = !degradeReasons.isEmpty();
        ArtifactAssignment assignment = artifactRegistry.assign(userId);
        String rankFusionBucket = experiment.layerBuckets().getOrDefault("rank_fusion", "unknown");
        metrics.record(totalLatencyMs, degraded, items.isEmpty(), channel, rankFusionBucket);

        Map<String, Integer> recallSizes = new LinkedHashMap<>(recall.sizes());
        DebugInfo debug = Boolean.TRUE.equals(request.debug())
                ? new DebugInfo(
                        totalLatencyMs,
                        recallSizes,
                        recall.maxLatencyMs(),
                        (prerankDone - recallDone) / 1_000_000L,
                        (rankDone - prerankDone) / 1_000_000L,
                        (rerankDone - rankDone) / 1_000_000L,
                        experiment.rankWeights(),
                        experimentService.version(),
                        properties.totalTimeoutMs())
                : null;

        log.info("recommend trace_id={} user_id={} channel={} exp_bucket={} model_version={} "
                        + "artifact_role={} recall_size={} result_size={} degrade={} reasons={} latency_ms={}",
                traceId, userId, channel, experiment.expBucket(), assignment.version(),
                assignment.role(), recallSizes, items.size(), degraded, degradeReasons, totalLatencyMs);

        return new RecommendResponse(
                traceId,
                experiment.expBucket(),
                experiment.layerBuckets(),
                assignment.version(),
                assignment.role(),
                items,
                degraded,
                degradeReasons,
                debug);
    }

    private RecallResult popularFallback(UserProfile user, FeatureSnapshot snapshot, String channel) {
        List<ScoredDrama> popular = popularRecall.recall(
                user, snapshot, properties.rankLimit(), channel);
        return new RecallResult(
                List.of(new ChannelResult("popular_fallback", popular, 0L)),
                List.of("fallback_popular"));
    }

    private RecommendItem toItem(Candidate candidate) {
        return new RecommendItem(
                candidate.drama().dramaId(),
                candidate.drama().title(),
                candidate.drama().genre(),
                candidate.episode().episodeId(),
                candidate.episode().epNo(),
                Math.round(candidate.finalScore() * 10_000.0) / 10_000.0,
                List.copyOf(candidate.recallTags()),
                candidate.rankScores());
    }

    private String normalizeUserId(String userId) {
        if (userId == null || userId.isBlank()) {
            throw new IllegalArgumentException("user_id is required");
        }
        return userId.trim();
    }

    private int clampLimit(Integer requested) {
        int value = requested == null ? properties.defaultPageSize() : requested;
        return Math.max(1, Math.min(50, value));
    }

    private <T> List<T> concat(List<T> left, List<T> right) {
        List<T> result = new ArrayList<>(left);
        result.addAll(right);
        return result;
    }
}
