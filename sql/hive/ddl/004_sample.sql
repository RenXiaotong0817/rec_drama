-- Training samples. Labels are intentionally kept separate from features so that
-- online and offline feature assembly can be validated against the same schema.

CREATE TABLE IF NOT EXISTS rec_drama_sample_rank_di (
    sample_id        STRING,
    user_id          STRING,
    drama_id         STRING,
    episode_id       STRING,
    channel          STRING,
    pos              INT,
    label_click      INT,
    label_valid_play INT,
    label_finish     INT,
    label_next_ep    INT,
    duration_bucket  INT,
    user_feature_json STRING,
    drama_feature_json STRING,
    seq_feature_json STRING
)
COMMENT 'multi-task ranker training sample'
PARTITIONED BY (dt STRING)
STORED AS PARQUET;

CREATE TABLE IF NOT EXISTS rec_drama_sample_recall_di (
    sample_id      STRING,
    user_id        STRING,
    drama_id       STRING,
    episode_id     STRING,
    label          INT COMMENT '1 positive, 0 negative',
    negative_type  STRING COMMENT 'in_batch/hard/genre_hard/none',
    user_feature_json  STRING,
    item_feature_json  STRING
)
COMMENT 'two-tower recall training sample'
PARTITIONED BY (dt STRING)
STORED AS PARQUET;
