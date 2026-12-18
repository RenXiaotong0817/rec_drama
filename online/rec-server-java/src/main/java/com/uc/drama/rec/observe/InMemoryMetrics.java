package com.uc.drama.rec.observe;

import java.lang.management.ManagementFactory;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

import org.springframework.stereotype.Component;

/**
 * 模块：内存指标实现
 * 作用：进程内累计 QPS/延迟/降级等，供 /metrics 与 JSON 快照。
 */
@Component
public class InMemoryMetrics implements MetricsFacade {

    private static final int MAX_SAMPLES = 2_000;
    private static final double[] LATENCY_BOUNDS_MS = {5, 10, 25, 50, 100, 250, 500};

    private final AtomicLong requests = new AtomicLong();
    private final AtomicLong degraded = new AtomicLong();
    private final AtomicLong empty = new AtomicLong();
    private final AtomicLong latencySum = new AtomicLong();
    private final Deque<Long> latencies = new ArrayDeque<>();

    private final ConcurrentHashMap<String, AtomicLong> labeledRequests = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, AtomicLong> labeledDegraded = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, AtomicLong> labeledEmpty = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, AtomicLong> labeledLatencySum = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, AtomicLong> labeledLatencyCount = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, long[]> labeledLatencyBuckets = new ConcurrentHashMap<>();

    private volatile String stableVersion = "none";
    private volatile String canaryVersion = "";

    @Override
    public void record(long latencyMs, boolean isDegraded, boolean isEmpty) {
        record(latencyMs, isDegraded, isEmpty, "unknown", "unknown");
    }

    @Override
    public void record(long latencyMs, boolean isDegraded, boolean isEmpty, String channel, String bucket) {
        String safeChannel = sanitize(channel);
        String safeBucket = sanitize(bucket);
        String key = safeChannel + "|" + safeBucket;

        requests.incrementAndGet();
        latencySum.addAndGet(latencyMs);
        labeledRequests.computeIfAbsent(key, ignored -> new AtomicLong()).incrementAndGet();
        labeledLatencySum.computeIfAbsent(key, ignored -> new AtomicLong()).addAndGet(latencyMs);
        labeledLatencyCount.computeIfAbsent(key, ignored -> new AtomicLong()).incrementAndGet();
        long[] hist = labeledLatencyBuckets.computeIfAbsent(key, ignored -> new long[LATENCY_BOUNDS_MS.length + 1]);
        synchronized (hist) {
            hist[bucketIndex(latencyMs)]++;
        }
        if (isDegraded) {
            degraded.incrementAndGet();
            labeledDegraded.computeIfAbsent(key, ignored -> new AtomicLong()).incrementAndGet();
        }
        if (isEmpty) {
            empty.incrementAndGet();
            labeledEmpty.computeIfAbsent(key, ignored -> new AtomicLong()).incrementAndGet();
        }
        synchronized (this) {
            latencies.addLast(latencyMs);
            while (latencies.size() > MAX_SAMPLES) {
                latencies.removeFirst();
            }
        }
    }

    public void setArtifactVersions(String stable, String canary) {
        this.stableVersion = stable == null || stable.isBlank() ? "none" : stable;
        this.canaryVersion = canary == null ? "" : canary;
    }

    @Override
    public Map<String, Object> snapshot() {
        long total = requests.get();
        double avg = total == 0 ? 0.0 : (double) latencySum.get() / total;
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("requests", total);
        body.put("degraded", degraded.get());
        body.put("empty", empty.get());
        body.put("degrade_rate", total == 0 ? 0.0 : round((double) degraded.get() / total));
        body.put("empty_rate", total == 0 ? 0.0 : round((double) empty.get() / total));
        body.put("avg_latency_ms", round(avg));
        body.put("p99_latency_ms", percentile(0.99));
        body.put("uptime_ms", ManagementFactory.getRuntimeMXBean().getUptime());
        body.put("stable_version", stableVersion);
        body.put("canary_version", canaryVersion.isBlank() ? null : canaryVersion);
        return body;
    }

    @Override
    public String prometheusText() {
        StringBuilder out = new StringBuilder();
        out.append("# HELP rec_requests_total Total recommendation requests.\n");
        out.append("# TYPE rec_requests_total counter\n");
        for (Map.Entry<String, AtomicLong> entry : labeledRequests.entrySet()) {
            String[] parts = entry.getKey().split("\\|", 2);
            out.append("rec_requests_total{channel=\"")
                    .append(parts[0])
                    .append("\",bucket=\"")
                    .append(parts[1])
                    .append("\"} ")
                    .append(entry.getValue().get())
                    .append('\n');
        }

        out.append("# HELP rec_degraded_total Degraded recommendation responses.\n");
        out.append("# TYPE rec_degraded_total counter\n");
        for (Map.Entry<String, AtomicLong> entry : labeledDegraded.entrySet()) {
            String[] parts = entry.getKey().split("\\|", 2);
            out.append("rec_degraded_total{channel=\"")
                    .append(parts[0])
                    .append("\",bucket=\"")
                    .append(parts[1])
                    .append("\"} ")
                    .append(entry.getValue().get())
                    .append('\n');
        }

        out.append("# HELP rec_empty_total Empty recommendation responses.\n");
        out.append("# TYPE rec_empty_total counter\n");
        for (Map.Entry<String, AtomicLong> entry : labeledEmpty.entrySet()) {
            String[] parts = entry.getKey().split("\\|", 2);
            out.append("rec_empty_total{channel=\"")
                    .append(parts[0])
                    .append("\",bucket=\"")
                    .append(parts[1])
                    .append("\"} ")
                    .append(entry.getValue().get())
                    .append('\n');
        }

        out.append("# HELP rec_latency_ms Recommendation latency in milliseconds.\n");
        out.append("# TYPE rec_latency_ms histogram\n");
        for (Map.Entry<String, long[]> entry : labeledLatencyBuckets.entrySet()) {
            String[] parts = entry.getKey().split("\\|", 2);
            String channel = parts[0];
            String bucket = parts[1];
            long[] hist;
            synchronized (entry.getValue()) {
                hist = entry.getValue().clone();
            }
            long cumulative = 0;
            for (int i = 0; i < LATENCY_BOUNDS_MS.length; i++) {
                cumulative += hist[i];
                out.append("rec_latency_ms_bucket{le=\"")
                        .append(trim(LATENCY_BOUNDS_MS[i]))
                        .append("\",channel=\"")
                        .append(channel)
                        .append("\",bucket=\"")
                        .append(bucket)
                        .append("\"} ")
                        .append(cumulative)
                        .append('\n');
            }
            cumulative += hist[LATENCY_BOUNDS_MS.length];
            out.append("rec_latency_ms_bucket{le=\"+Inf\",channel=\"")
                    .append(channel)
                    .append("\",bucket=\"")
                    .append(bucket)
                    .append("\"} ")
                    .append(cumulative)
                    .append('\n');
            long sum = labeledLatencySum.getOrDefault(entry.getKey(), new AtomicLong()).get();
            long count = labeledLatencyCount.getOrDefault(entry.getKey(), new AtomicLong()).get();
            out.append("rec_latency_ms_sum{channel=\"")
                    .append(channel)
                    .append("\",bucket=\"")
                    .append(bucket)
                    .append("\"} ")
                    .append(sum)
                    .append('\n');
            out.append("rec_latency_ms_count{channel=\"")
                    .append(channel)
                    .append("\",bucket=\"")
                    .append(bucket)
                    .append("\"} ")
                    .append(count)
                    .append('\n');
        }

        out.append("# HELP rec_artifact_info Currently loaded artifact versions.\n");
        out.append("# TYPE rec_artifact_info gauge\n");
        out.append("rec_artifact_info{version=\"")
                .append(escape(stableVersion))
                .append("\",role=\"stable\"} 1\n");
        if (!canaryVersion.isBlank()) {
            out.append("rec_artifact_info{version=\"")
                    .append(escape(canaryVersion))
                    .append("\",role=\"canary\"} 1\n");
        }
        return out.toString();
    }

    private int bucketIndex(long latencyMs) {
        for (int i = 0; i < LATENCY_BOUNDS_MS.length; i++) {
            if (latencyMs <= LATENCY_BOUNDS_MS[i]) {
                return i;
            }
        }
        return LATENCY_BOUNDS_MS.length;
    }

    private long percentile(double quantile) {
        List<Long> sorted;
        synchronized (this) {
            if (latencies.isEmpty()) {
                return 0L;
            }
            sorted = new ArrayList<>(latencies);
        }
        sorted.sort(Long::compareTo);
        int index = (int) Math.ceil(quantile * sorted.size()) - 1;
        return sorted.get(Math.max(0, Math.min(sorted.size() - 1, index)));
    }

    private double round(double value) {
        return Math.round(value * 10_000.0) / 10_000.0;
    }

    private static String sanitize(String value) {
        if (value == null || value.isBlank()) {
            return "unknown";
        }
        return value.replaceAll("[^A-Za-z0-9_.=;-]", "_");
    }

    private static String escape(String value) {
        return value.replace("\\", "\\\\").replace("\"", "\\\"");
    }

    private static String trim(double value) {
        if (value == (long) value) {
            return Long.toString((long) value);
        }
        return Double.toString(value);
    }
}
