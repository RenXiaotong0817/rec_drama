package com.uc.drama.rec.recall;

import java.util.List;

import org.springframework.stereotype.Component;

import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.ScoredDrama;
import com.uc.drama.rec.model.UserProfile;

/**
 * 模块：生成式召回通道
 * 作用：调用 GenerativeRecallClient 出候选；默认本地索引/Mock，非真实 LLM 在线。
 */
@Component
public class GenerativeRecallChannel implements RecallChannel {

    private final GenerativeRecallClient client;

    public GenerativeRecallChannel(GenerativeRecallClient client) {
        this.client = client;
    }

    @Override
    public String name() {
        return "generative";
    }

    @Override
    public List<ScoredDrama> recall(UserProfile user, FeatureSnapshot snapshot, int limit, String requestChannel) {
        return client.recall(user, snapshot, limit);
    }
}
