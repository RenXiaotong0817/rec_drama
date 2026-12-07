package com.uc.drama.rec.recall;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import com.uc.drama.rec.config.RecProperties;
import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.ScoredDrama;
import com.uc.drama.rec.model.UserProfile;

/**
 * 模块：多路召回编排
 * 作用：并行跑 popular/genre/vector/i2i/exploration/generative，汇总并控超时。
 */
@Component
public class RecallOrchestrator {

    private static final Logger log = LoggerFactory.getLogger(RecallOrchestrator.class);

    private final List<RecallChannel> channels;
    private final ExecutorService executor;
    private final RecProperties properties;

    public RecallOrchestrator(List<RecallChannel> channels, ExecutorService executor, RecProperties properties) {
        this.channels = channels;
        this.executor = executor;
        this.properties = properties;
    }

    public RecallResult recall(UserProfile user, FeatureSnapshot snapshot, Map<String, Integer> quotas,
            String requestChannel) {
        List<Future<ChannelResult>> futures = new ArrayList<>();
        List<String> names = new ArrayList<>();
        for (RecallChannel channel : channels) {
            int quota = quotas.getOrDefault(channel.name(), properties.defaultRecallQuota());
            if (quota <= 0) {
                continue;
            }
            names.add(channel.name());
            futures.add(executor.submit(() -> timedRecall(channel, user, snapshot, quota, requestChannel)));
        }

        List<ChannelResult> results = new ArrayList<>();
        List<String> degradeReasons = new ArrayList<>();
        long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(properties.totalTimeoutMs());
        for (int i = 0; i < futures.size(); i++) {
            Future<ChannelResult> future = futures.get(i);
            String name = names.get(i);
            long remainingMs = TimeUnit.NANOSECONDS.toMillis(deadline - System.nanoTime());
            if (remainingMs <= 0) {
                future.cancel(true);
                degradeReasons.add("recall_timeout:" + name);
                continue;
            }
            try {
                long waitMs = Math.min(remainingMs, properties.recallTimeoutMs());
                results.add(future.get(waitMs, TimeUnit.MILLISECONDS));
            } catch (TimeoutException e) {
                future.cancel(true);
                degradeReasons.add("recall_timeout:" + name);
                log.warn("recall timeout channel={}", name);
            } catch (ExecutionException e) {
                degradeReasons.add("recall_error:" + name);
                log.warn("recall failed channel={}", name, e.getCause());
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                degradeReasons.add("recall_interrupted:" + name);
                break;
            }
        }
        return new RecallResult(results, degradeReasons);
    }

    private ChannelResult timedRecall(RecallChannel channel, UserProfile user, FeatureSnapshot snapshot,
            int quota, String requestChannel) {
        long start = System.nanoTime();
        List<ScoredDrama> items = channel.recall(user, snapshot, quota, requestChannel);
        long latencyMs = (System.nanoTime() - start) / 1_000_000L;
        return new ChannelResult(channel.name(), items, latencyMs);
    }
}
