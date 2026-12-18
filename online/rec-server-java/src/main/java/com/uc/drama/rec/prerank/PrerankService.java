package com.uc.drama.rec.prerank;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.springframework.stereotype.Component;

import com.uc.drama.rec.config.RecProperties;
import com.uc.drama.rec.model.Candidate;
import com.uc.drama.rec.model.Drama;
import com.uc.drama.rec.model.Episode;
import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.ScoredDrama;
import com.uc.drama.rec.model.UserProfile;
import com.uc.drama.rec.recall.ChannelResult;

/**
 * 模块：粗排
 * 作用：多路候选按剧合并去重、挂下一集、轻量打分截断。
 */
@Component
public class PrerankService {

    private final RecProperties properties;

    public PrerankService(RecProperties properties) {
        this.properties = properties;
    }

    public List<Candidate> build(List<ChannelResult> channels, UserProfile user, FeatureSnapshot snapshot) {
        Map<String, Merged> merged = new LinkedHashMap<>();
        for (ChannelResult channel : channels) {
            for (ScoredDrama scored : channel.items()) {
                merged.computeIfAbsent(scored.dramaId(), ignored -> new Merged())
                        .add(scored.score(), channel.channel());
            }
        }

        Set<String> blacklist = new HashSet<>(properties.blacklistDramas());
        List<Candidate> candidates = new ArrayList<>();
        for (Map.Entry<String, Merged> entry : merged.entrySet()) {
            if (blacklist.contains(entry.getKey())) {
                continue;
            }
            Drama drama = snapshot.dramas().get(entry.getKey());
            if (drama == null) {
                continue;
            }
            Episode next = snapshot.nextEpisode(user.userId(), drama.dramaId()).orElse(null);
            if (next == null) {
                continue;
            }
            double affinity = snapshot.genreAffinity(user.userId(), drama.genre());
            Candidate candidate = new Candidate(drama, next, entry.getValue().score(), affinity);
            candidate.recallTags().addAll(entry.getValue().tags());
            candidate.prerankScore(0.55 * clamp(entry.getValue().score())
                    + 0.25 * drama.heatPrior()
                    + 0.20 * affinity);
            candidates.add(candidate);
        }

        return candidates.stream()
                .sorted(Comparator.comparingDouble((Candidate candidate) -> candidate.prerankScore()).reversed()
                        .thenComparing(candidate -> candidate.drama().dramaId()))
                .limit(properties.prerankLimit())
                .toList();
    }

    private double clamp(double value) {
        return Math.max(0.0, Math.min(1.0, value));
    }

    private static final class Merged {
        private double score;
        private final Set<String> tags = new LinkedHashSet<>();

        void add(double value, String channel) {
            this.score = Math.max(this.score, value);
            this.tags.add(channel);
        }

        double score() {
            return score;
        }

        Set<String> tags() {
            return tags;
        }
    }
}
