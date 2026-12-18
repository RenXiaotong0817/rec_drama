package com.uc.drama.rec.model;

import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.Map;
import java.util.Set;

/**
 * 模块：在线候选
 * 作用：贯穿粗排/精排/重排的剧+集载体（召回分、多任务分、最终分）。
 */
public final class Candidate {

    private final Drama drama;
    private final Episode episode;
    private final double recallScore;
    private final Set<String> recallTags = new LinkedHashSet<>();
    private final double genreAffinity;
    private final Map<String, Double> rankScores = new LinkedHashMap<>();
    private double prerankScore;
    private double finalScore;

    public Candidate(Drama drama, Episode episode, double recallScore, double genreAffinity) {
        this.drama = drama;
        this.episode = episode;
        this.recallScore = recallScore;
        this.genreAffinity = genreAffinity;
    }

    public Drama drama() {
        return drama;
    }

    public Episode episode() {
        return episode;
    }

    public double recallScore() {
        return recallScore;
    }

    public Set<String> recallTags() {
        return recallTags;
    }

    public double genreAffinity() {
        return genreAffinity;
    }

    public Map<String, Double> rankScores() {
        return rankScores;
    }

    public double prerankScore() {
        return prerankScore;
    }

    public void prerankScore(double score) {
        this.prerankScore = score;
    }

    public double finalScore() {
        return finalScore;
    }

    public void finalScore(double score) {
        this.finalScore = score;
    }
}
