package com.uc.drama.rec.model;

import java.util.List;

/**
 * 模块：用户画像
 * 作用：在线用的用户侧特征与序列摘要。
 */
public record UserProfile(
        String userId,
        String gender,
        String ageBucket,
        String cityLevel,
        List<String> declaredGenres,
        List<String> newsInterestTags,
        int activeDays1,
        int activeDays7,
        int activeDays30,
        double followRate,
        List<String> longTermDramaIds,
        List<String> sessionDramaIds
) {
    public UserProfile {
        declaredGenres = declaredGenres == null ? List.of() : List.copyOf(declaredGenres);
        newsInterestTags = newsInterestTags == null ? List.of() : List.copyOf(newsInterestTags);
        longTermDramaIds = longTermDramaIds == null ? List.of() : List.copyOf(longTermDramaIds);
        sessionDramaIds = sessionDramaIds == null ? List.of() : List.copyOf(sessionDramaIds);
    }

    public static UserProfile anonymous(String userId) {
        return new UserProfile(userId, "U", "unknown", "unknown",
                List.of(), List.of(), 0, 0, 0, 0.0, List.of(), List.of());
    }

    public boolean isCold() {
        return activeDays30 <= 2;
    }
}
