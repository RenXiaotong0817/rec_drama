package com.uc.drama.rec.recall;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.PriorityQueue;

/**
 * 模块：暴力向量检索
 * 作用：小规模下全量扫向量；也作 HNSW 回退。
 */
final class BruteForceIndex {

    private final List<String> ids;
    private final double[][] vectors;

    BruteForceIndex(List<String> ids, double[][] vectors) {
        this.ids = List.copyOf(ids);
        this.vectors = vectors;
    }

    List<Hit> search(double[] query, int topK) {
        if (ids.isEmpty() || topK <= 0) {
            return List.of();
        }
        double[] normalizedQuery = normalize(query);
        PriorityQueue<Hit> heap = new PriorityQueue<>(Comparator.comparingDouble(Hit::score));
        for (int i = 0; i < ids.size(); i++) {
            double score = dot(normalizedQuery, vectors[i]);
            if (score <= 0.0) {
                continue;
            }
            Hit hit = new Hit(ids.get(i), score);
            if (heap.size() < topK) {
                heap.offer(hit);
            } else if (score > heap.peek().score()) {
                heap.poll();
                heap.offer(hit);
            }
        }
        List<Hit> result = new ArrayList<>(heap);
        result.sort(Comparator.comparingDouble(Hit::score).reversed().thenComparing(Hit::id));
        return result;
    }

    static double[] normalize(double[] vector) {
        double norm = 0.0;
        for (double value : vector) {
            norm += value * value;
        }
        if (norm <= 0.0) {
            return new double[vector.length];
        }
        double scale = 1.0 / Math.sqrt(norm);
        double[] out = new double[vector.length];
        for (int i = 0; i < vector.length; i++) {
            out[i] = vector[i] * scale;
        }
        return out;
    }

    static double dot(double[] a, double[] b) {
        double sum = 0.0;
        int n = Math.min(a.length, b.length);
        for (int i = 0; i < n; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    record Hit(String id, double score) {
    }
}
