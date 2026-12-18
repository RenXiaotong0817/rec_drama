package com.uc.drama.rec.recall;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.PriorityQueue;
import java.util.Set;

/**
 * 模块：HNSW 检索
 * 作用：在近线预构建邻接图上做近邻搜索；向量已 L2 归一化，点积≈余弦。
 */
final class HnswIndex {

    private final List<String> ids;
    private final double[][] vectors;
    private final int[][] graph;
    private final int efSearch;
    private final BruteForceIndex bruteFallback;

    HnswIndex(List<String> ids, double[][] vectors, int[][] graph, int efSearch) {
        this.ids = List.copyOf(ids);
        this.vectors = vectors;
        this.graph = graph;
        this.efSearch = Math.max(1, efSearch);
        this.bruteFallback = new BruteForceIndex(ids, vectors);
    }

    List<BruteForceIndex.Hit> search(double[] query, int topK) {
        if (ids.isEmpty() || topK <= 0) {
            return List.of();
        }
        if (!hasEdges()) {
            return bruteFallback.search(query, topK);
        }
        double[] normalizedQuery = BruteForceIndex.normalize(query);
        int best = Math.floorMod(ids.get(0).hashCode(), ids.size());
        double bestScore = BruteForceIndex.dot(normalizedQuery, vectors[best]);
        Set<Integer> visited = new HashSet<>();
        visited.add(best);
        boolean improved = true;
        while (improved) {
            improved = false;
            for (int neighbor : graph[best]) {
                if (!visited.add(neighbor)) {
                    continue;
                }
                double score = BruteForceIndex.dot(normalizedQuery, vectors[neighbor]);
                if (score > bestScore) {
                    bestScore = score;
                    best = neighbor;
                    improved = true;
                }
            }
        }

        PriorityQueue<Node> explore = new PriorityQueue<>(
                Comparator.comparingDouble(Node::score).reversed().thenComparingInt(Node::index));
        PriorityQueue<Node> top = new PriorityQueue<>(
                Comparator.comparingDouble(Node::score).thenComparingInt(Node::index));
        Set<Integer> seen = new HashSet<>();
        explore.offer(new Node(best, BruteForceIndex.dot(normalizedQuery, vectors[best])));
        seen.add(best);

        while (!explore.isEmpty()) {
            Node current = explore.poll();
            if (top.size() >= efSearch && current.score() < top.peek().score()) {
                break;
            }
            pushTop(top, current, efSearch);
            for (int neighbor : graph[current.index()]) {
                if (!seen.add(neighbor)) {
                    continue;
                }
                double score = BruteForceIndex.dot(normalizedQuery, vectors[neighbor]);
                Node node = new Node(neighbor, score);
                if (top.size() < efSearch || score > top.peek().score()) {
                    explore.offer(node);
                    pushTop(top, node, efSearch);
                }
            }
        }

        // Learned embeddings have signed cosines, so keep every neighbor and let
        // the caller decide whether non-positive scores are meaningful.
        List<BruteForceIndex.Hit> hits = new ArrayList<>();
        for (Node node : top) {
            hits.add(new BruteForceIndex.Hit(ids.get(node.index()), node.score()));
        }
        hits.sort(Comparator.comparingDouble(BruteForceIndex.Hit::score).reversed()
                .thenComparing(BruteForceIndex.Hit::id));
        if (hits.size() > topK) {
            return List.copyOf(hits.subList(0, topK));
        }
        return hits;
    }

    private boolean hasEdges() {
        for (int[] neighbors : graph) {
            if (neighbors != null && neighbors.length > 0) {
                return true;
            }
        }
        return false;
    }

    private static void pushTop(PriorityQueue<Node> top, Node node, int limit) {
        top.offer(node);
        while (top.size() > limit) {
            top.poll();
        }
    }

    private record Node(int index, double score) {
    }
}
