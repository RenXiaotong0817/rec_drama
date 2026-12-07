package com.uc.drama.rec.recall;

import java.util.List;

import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.ScoredDrama;
import com.uc.drama.rec.model.UserProfile;

/**
 * 模块：召回通道接口
 * 作用：统一各路召回的 name() / recall() 契约，方便并行编排。
 */
public interface RecallChannel {

    String name();

    List<ScoredDrama> recall(UserProfile user, FeatureSnapshot snapshot, int limit, String requestChannel);
}
