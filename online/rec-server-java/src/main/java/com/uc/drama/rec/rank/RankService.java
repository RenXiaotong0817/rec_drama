package com.uc.drama.rec.rank;

import java.util.Comparator;
import java.util.List;
import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import com.uc.drama.rec.config.RecProperties;
import com.uc.drama.rec.model.Candidate;
import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.UserProfile;

/**
 * 模块：精排
 * 作用：多任务打分（click/valid_play/finish/next_ep）并融合成最终分。
 * 说明：有 rank_model 用 OnlineRankModel；否则回退 P0 规则。融合可用 DecisionFusion 或实验权重。
 */
@Component
public class RankService {

    private static final Logger log = LoggerFactory.getLogger(RankService.class);

    private static final Map<String, Double> DEFAULT_WEIGHTS = Map.of(
            "click", 0.25,
            "valid_play", 0.30,
            "finish", 0.25,
            "next_ep", 0.20);

    private final RecProperties properties;
    private final OnlineRankModel onlineRankModel;
    private final DecisionFusion decisionFusion;

    public RankService(
            RecProperties properties,
            OnlineRankModel onlineRankModel,
            DecisionFusion decisionFusion) {
        this.properties = properties;
        this.onlineRankModel = onlineRankModel;
        this.decisionFusion = decisionFusion;
    }

    public List<Candidate> rank(List<Candidate> candidates, UserProfile user, FeatureSnapshot snapshot,
            Map<String, Double> configuredWeights, String channel, boolean useDecisionModel) {
        Map<String, Double> weights = configuredWeights == null || configuredWeights.isEmpty()
                ? DEFAULT_WEIGHTS
                : configuredWeights;

        if (!applyModel(candidates, user, snapshot, weights, channel, useDecisionModel)) {
            applyRules(candidates, user, snapshot, weights, useDecisionModel);
        }

        return candidates.stream()
                .sorted(Comparator.comparingDouble((Candidate candidate) -> candidate.finalScore()).reversed()
                        .thenComparing(candidate -> candidate.drama().dramaId()))
                .limit(properties.rankLimit())
                .toList();
    }

    public boolean modelFallback() {
        return onlineRankModel.fallback();
    }

    public boolean decisionFallback() {
        return decisionFusion.fallback();
    }

    private boolean applyModel(List<Candidate> candidates, UserProfile user, FeatureSnapshot snapshot,
            Map<String, Double> weights, String channel, boolean useDecisionModel) {
        if (!onlineRankModel.ready()) {
            return false;
        }
        try {
            int pos = 1;
            for (Candidate candidate : candidates) {
                Map<String, Double> scores = onlineRankModel.predict(user, candidate, snapshot, channel, pos++);
                double fused = fuseScores(user.userId(), scores, weights, useDecisionModel);
                candidate.rankScores().clear();
                for (Map.Entry<String, Double> entry : scores.entrySet()) {
                    candidate.rankScores().put(entry.getKey(), round(entry.getValue()));
                }
                candidate.finalScore(round(fused + stableNoise(user.userId(), candidate.drama().dramaId())));
            }
            return true;
        } catch (RuntimeException e) {
            log.warn("online rank model inference failed user_id={}; falling back to P0 rules",
                    user.userId(), e);
            return false;
        }
    }

    private void applyRules(List<Candidate> candidates, UserProfile user, FeatureSnapshot snapshot,
            Map<String, Double> weights, boolean useDecisionModel) {
        for (Candidate candidate : candidates) {
            double affinity = candidate.genreAffinity();
            double heat = candidate.drama().heatPrior();
            double recall = clamp(candidate.recallScore());
            double newness = candidate.drama().isNew() ? 1.0 : 0.0;
            double durationSweet = durationSweet(candidate);
            boolean continues = snapshot.progress(user.userId(), candidate.drama().dramaId()) > 0;
            double continuation = continues ? 1.0 : 0.3;

            double click = sigmoid(1.60 * affinity + 0.80 * heat + 0.50 * recall + 0.20 * newness - 0.60);
            double validPlay = sigmoid(1.30 * affinity + 0.70 * heat + 0.40 * recall + 0.30 * newness - 0.40);
            double finish = sigmoid(1.10 * affinity + 0.50 * heat + 0.30 * durationSweet
                    + 0.20 * continuation - 0.25);
            double nextEp = sigmoid(1.40 * affinity + 0.60 * heat + 0.50 * continuation
                    + 0.20 * recall - 0.70);

            Map<String, Double> scores = Map.of(
                    "click", click,
                    "valid_play", validPlay,
                    "finish", finish,
                    "next_ep", nextEp);
            double fused = fuseScores(user.userId(), scores, weights, useDecisionModel);

            candidate.rankScores().clear();
            candidate.rankScores().put("click", round(click));
            candidate.rankScores().put("valid_play", round(validPlay));
            candidate.rankScores().put("finish", round(finish));
            candidate.rankScores().put("next_ep", round(nextEp));
            candidate.finalScore(round(fused + stableNoise(user.userId(), candidate.drama().dramaId())));
        }
    }

    private double fuseScores(
            String userId,
            Map<String, Double> scores,
            Map<String, Double> weights,
            boolean useDecisionModel) {
        if (useDecisionModel && decisionFusion.ready()) {
            try {
                return decisionFusion.fuse(userId, scores);
            } catch (RuntimeException e) {
                log.warn("decision fusion failed user_id={}; falling back to exp rank_fusion", userId, e);
            }
        }
        double fused = 0.0;
        for (String task : DEFAULT_WEIGHTS.keySet()) {
            fused += weight(weights, task) * scores.getOrDefault(task, 0.0);
        }
        return fused;
    }

    private double durationSweet(Candidate candidate) {
        double midpoint = 120_000.0;
        double distance = Math.abs(candidate.episode().durationMs() - midpoint);
        return clamp(1.0 - distance / midpoint);
    }

    private double weight(Map<String, Double> weights, String name) {
        return weights.getOrDefault(name, DEFAULT_WEIGHTS.getOrDefault(name, 0.0));
    }

    private double stableNoise(String userId, String dramaId) {
        int hash = Math.floorMod((userId + "|" + dramaId).hashCode(), 1_000);
        return hash / 100_000.0;
    }

    private double sigmoid(double value) {
        return 1.0 / (1.0 + Math.exp(-value));
    }

    private double clamp(double value) {
        return Math.max(0.0, Math.min(1.0, value));
    }

    private double round(double value) {
        return Math.round(value * 10_000.0) / 10_000.0;
    }
}
