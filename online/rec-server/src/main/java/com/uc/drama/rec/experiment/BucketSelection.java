package com.uc.drama.rec.experiment;

/**
 * 模块：单层分桶结果
 * 作用：一层实验命中的 bucket 名与参数。
 */
public record BucketSelection(String layer, String bucket, ExperimentBucket config) {
}
