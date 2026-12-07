-- DWD: exposure-centered consumption facts, one row per exposure.

CREATE TABLE IF NOT EXISTS rec_drama_dwd_consume_di (
    exp_id          STRING COMMENT 'exposure request id',
    user_id         STRING COMMENT 'user id',
    drama_id        STRING COMMENT 'drama id',
    episode_id      STRING COMMENT 'episode id',
    channel         STRING COMMENT 'traffic channel',
    pos             INT    COMMENT 'position in the request',
    ts              TIMESTAMP COMMENT 'exposure timestamp',
    play_duration_ms BIGINT COMMENT 'play duration, 0 when not clicked',
    label_click     INT    COMMENT '1 when a play event exists',
    label_valid_play INT   COMMENT '1 when valid play',
    label_finish    INT    COMMENT '1 when the episode is finished',
    label_next_ep   INT    COMMENT '1 when the next episode is started',
    is_cold_user    INT    COMMENT '1 for low-history users',
    is_new_drama    INT    COMMENT '1 for recently online dramas',
    same_drama_next INT    COMMENT '1 when candidate is the next episode of a consumed drama',
    progress_ep     INT    COMMENT 'user progress in the drama when exposed'
)
COMMENT 'exposure-centered consumption fact'
PARTITIONED BY (dt STRING)
STORED AS PARQUET;
