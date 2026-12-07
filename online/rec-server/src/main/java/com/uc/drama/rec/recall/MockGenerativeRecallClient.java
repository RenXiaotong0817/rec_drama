package com.uc.drama.rec.recall;

import java.util.List;

import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.ScoredDrama;
import com.uc.drama.rec.model.UserProfile;

/**
 * 模块：生成式召回 Mock
 * 作用：无索引时的占位实现，保证通道可插拔。
 * 说明：正式接线用 {@link LocalGenerativeRecallClient}（{@code @Primary}）。
 */
public class MockGenerativeRecallClient implements GenerativeRecallClient {

    @Override
    public List<ScoredDrama> recall(UserProfile user, FeatureSnapshot snapshot, int limit) {
        return List.of();
    }
}
