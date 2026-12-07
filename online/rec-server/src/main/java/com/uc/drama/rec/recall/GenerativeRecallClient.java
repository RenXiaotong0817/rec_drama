package com.uc.drama.rec.recall;

import java.util.List;

import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.ScoredDrama;
import com.uc.drama.rec.model.UserProfile;

/**
 * 模块：生成式召回客户端接口
 * 作用：抽象 generative 召回实现，便于替换 Mock/本地/远程。
 */
public interface GenerativeRecallClient {

    List<ScoredDrama> recall(UserProfile user, FeatureSnapshot snapshot, int limit);
}
