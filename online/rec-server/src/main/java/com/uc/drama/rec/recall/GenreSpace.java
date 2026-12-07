package com.uc.drama.rec.recall;

import java.util.List;

import com.uc.drama.rec.model.Drama;
import com.uc.drama.rec.model.FeatureSnapshot;
import com.uc.drama.rec.model.UserProfile;

/**
 * 模块：题材向量空间
 * 作用：题材到固定维度向量的映射，供本地向量召回使用。
 */
/**
 * Local stand-in for the trained drama embedding space. It keeps the serving
 * contract (vector similarity) while P0 runs without Faiss or ONNX.
 */
public final class GenreSpace {

    public static final List<String> GENRES = List.of(
            "都市", "古装", "悬疑", "甜宠", "逆袭", "年代", "脑洞", "家庭");

    private static final int DIM = GENRES.size() + 1;

    private GenreSpace() {
    }

    public static double[] userVector(UserProfile user, FeatureSnapshot snapshot) {
        double[] vector = new double[DIM];
        for (int i = 0; i < GENRES.size(); i++) {
            vector[i] = snapshot.genreAffinity(user.userId(), GENRES.get(i));
        }
        vector[GENRES.size()] = 0.40 * user.followRate();
        return vector;
    }

    public static double[] itemVector(Drama drama) {
        double[] vector = new double[DIM];
        int index = GENRES.indexOf(drama.genre());
        if (index >= 0) {
            vector[index] = 1.0;
        }
        vector[GENRES.size()] = 0.40 * drama.heatPrior();
        return vector;
    }

    public static double cosine(double[] a, double[] b) {
        double dot = 0.0;
        double normA = 0.0;
        double normB = 0.0;
        for (int i = 0; i < Math.min(a.length, b.length); i++) {
            dot += a[i] * b[i];
            normA += a[i] * a[i];
            normB += b[i] * b[i];
        }
        if (normA == 0.0 || normB == 0.0) {
            return 0.0;
        }
        return dot / (Math.sqrt(normA) * Math.sqrt(normB));
    }
}
