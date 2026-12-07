package com.uc.drama.rec.rerank;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.springframework.stereotype.Component;

import com.uc.drama.rec.config.RecProperties;
import com.uc.drama.rec.model.Candidate;

/**
 * 模块：重排
 * 作用：题材上限、新剧配额、同剧只出一条等业务约束，产出最终列表。
 */
@Component
public class RerankService {

    private final RecProperties properties;

    public RerankService(RecProperties properties) {
        this.properties = properties;
    }

    public List<Candidate> rerank(List<Candidate> ranked, int limit) {
        List<Candidate> selected = new ArrayList<>();
        Set<String> selectedDramas = new HashSet<>();
        Map<String, Integer> genreCounts = new HashMap<>();
        int newDramaCount = 0;

        for (int pass = 0; pass < 2 && selected.size() < limit; pass++) {
            for (Candidate candidate : ranked) {
                if (selected.size() >= limit) {
                    break;
                }
                if (!selectedDramas.add(candidate.drama().dramaId())) {
                    continue;
                }
                String genre = candidate.drama().genre();
                int genreCount = genreCounts.getOrDefault(genre, 0);
                boolean genreBlocked = pass == 0 && genreCount >= properties.maxPerGenre();
                boolean newBlocked = pass == 0
                        && candidate.drama().isNew()
                        && newDramaCount >= properties.maxNewDramaSlots();
                if (genreBlocked || newBlocked) {
                    selectedDramas.remove(candidate.drama().dramaId());
                    continue;
                }
                selected.add(candidate);
                genreCounts.merge(genre, 1, Integer::sum);
                if (candidate.drama().isNew()) {
                    newDramaCount++;
                }
            }
        }
        return selected;
    }
}
