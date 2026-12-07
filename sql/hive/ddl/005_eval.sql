-- Offline evaluation outputs. Publisher reads metrics.json from artifacts; these
-- tables keep the warehouse-side history for dashboards and interview walkthroughs.

CREATE TABLE IF NOT EXISTS rec_drama_eval_rank_di (
    model_version STRING,
    slice_type    STRING COMMENT 'overall/new_user/new_drama/channel',
    slice_value   STRING,
    auc           DOUBLE,
    gauc          DOUBLE,
    logloss       DOUBLE,
    sample_cnt    BIGINT,
    positive_cnt  BIGINT
)
COMMENT 'rank model evaluation by slice'
PARTITIONED BY (dt STRING)
STORED AS PARQUET;

CREATE TABLE IF NOT EXISTS rec_drama_eval_recall_di (
    model_version   STRING,
    recall_channel  STRING,
    recall_at_k     DOUBLE,
    coverage        DOUBLE,
    novelty         DOUBLE,
    candidate_cnt   BIGINT
)
COMMENT 'recall evaluation by channel'
PARTITIONED BY (dt STRING)
STORED AS PARQUET;
