-- Feature tables consumed by offline training and nearline publishers.

CREATE TABLE IF NOT EXISTS rec_drama_feat_user_di (
    user_id              STRING,
    active_days_1d       INT,
    active_days_7d       INT,
    active_days_30d      INT,
    follow_rate          DOUBLE,
    declared_genres      ARRAY<STRING>,
    news_interest_tags   ARRAY<STRING>,
    long_term_drama_ids  ARRAY<STRING>,
    long_term_genres     ARRAY<STRING>,
    session_drama_ids    ARRAY<STRING>,
    recent_click_cnt     INT,
    recent_valid_play_cnt INT,
    recent_finish_cnt    INT
)
COMMENT 'daily user feature snapshot'
PARTITIONED BY (dt STRING)
STORED AS PARQUET;

CREATE TABLE IF NOT EXISTS rec_drama_feat_drama_di (
    drama_id        STRING,
    title           STRING,
    genre           STRING,
    series_status   STRING,
    online_time     DATE,
    online_days     INT,
    heat_prior      DOUBLE,
    episode_count   INT,
    is_new          INT,
    expose_cnt      BIGINT,
    click_cnt       BIGINT,
    valid_play_cnt  BIGINT,
    finish_cnt      BIGINT,
    next_ep_cnt     BIGINT,
    ctr             DOUBLE,
    valid_play_rate DOUBLE,
    finish_rate     DOUBLE,
    next_ep_rate    DOUBLE
)
COMMENT 'daily drama feature snapshot'
PARTITIONED BY (dt STRING)
STORED AS PARQUET;

CREATE TABLE IF NOT EXISTS rec_drama_feat_user_seq_di (
    user_id             STRING,
    session_drama_ids   ARRAY<STRING>,
    session_episode_ids ARRAY<STRING>,
    long_term_drama_ids ARRAY<STRING>,
    progress_map        MAP<STRING, INT>,
    seq_length          INT
)
COMMENT 'short and long user sequence snapshot'
PARTITIONED BY (dt STRING)
STORED AS PARQUET;
