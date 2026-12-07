-- ODS: raw exposure / playback / interaction logs and dimension snapshots.
-- Daily partitions use dt=yyyyMMdd. Local demo runs the same logical schema over CSV.

CREATE TABLE IF NOT EXISTS rec_drama_ods_expose_di (
    exp_id       STRING COMMENT 'exposure request id',
    user_id      STRING COMMENT 'user id',
    drama_id     STRING COMMENT 'drama id',
    episode_id   STRING COMMENT 'episode id',
    channel      STRING COMMENT 'feed/search/push/topic',
    pos          INT    COMMENT 'position in the request',
    ts           TIMESTAMP COMMENT 'server timestamp'
)
COMMENT 'drama feed exposure log'
PARTITIONED BY (dt STRING)
STORED AS PARQUET;

CREATE TABLE IF NOT EXISTS rec_drama_ods_play_di (
    exp_id           STRING COMMENT 'exposure request id',
    user_id          STRING COMMENT 'user id',
    drama_id         STRING COMMENT 'drama id',
    episode_id       STRING COMMENT 'episode id',
    play_duration_ms BIGINT COMMENT 'play duration in milliseconds',
    is_valid_play    INT    COMMENT '1 when duration passes the valid-play threshold',
    is_finish        INT    COMMENT '1 when the episode is finished',
    is_next_ep       INT    COMMENT '1 when the next episode is started',
    ts               TIMESTAMP COMMENT 'server timestamp'
)
COMMENT 'drama playback log'
PARTITIONED BY (dt STRING)
STORED AS PARQUET;

CREATE TABLE IF NOT EXISTS rec_drama_ods_action_di (
    exp_id     STRING COMMENT 'exposure request id',
    user_id    STRING COMMENT 'user id',
    drama_id   STRING COMMENT 'drama id',
    episode_id STRING COMMENT 'episode id',
    action     STRING COMMENT 'like/favorite/share/report',
    ts         TIMESTAMP COMMENT 'server timestamp'
)
COMMENT 'drama interaction log'
PARTITIONED BY (dt STRING)
STORED AS PARQUET;

CREATE TABLE IF NOT EXISTS rec_drama_ods_drama_meta_df (
    drama_id      STRING COMMENT 'drama id',
    title         STRING COMMENT 'drama title',
    genre         STRING COMMENT 'primary genre',
    series_status STRING COMMENT '连载/完结',
    online_time   DATE   COMMENT 'online date',
    heat_prior    DOUBLE COMMENT 'editorial/popularity prior',
    episode_count INT    COMMENT 'number of episodes',
    is_new        INT    COMMENT '1 when online within 14 days'
)
COMMENT 'drama dimension snapshot'
PARTITIONED BY (dt STRING)
STORED AS PARQUET;

CREATE TABLE IF NOT EXISTS rec_drama_ods_episode_meta_df (
    episode_id          STRING COMMENT 'episode id',
    drama_id            STRING COMMENT 'drama id',
    ep_no               INT    COMMENT 'episode number',
    duration_ms         BIGINT COMMENT 'episode duration',
    title               STRING COMMENT 'episode title',
    embedding_placeholder STRING COMMENT 'content embedding placeholder'
)
COMMENT 'episode dimension snapshot'
PARTITIONED BY (dt STRING)
STORED AS PARQUET;

CREATE TABLE IF NOT EXISTS rec_drama_ods_user_profile_df (
    user_id             STRING COMMENT 'user id',
    gender              STRING COMMENT 'F/M/U',
    age_bucket          STRING COMMENT 'age bucket',
    city_level          STRING COMMENT 'city tier',
    declared_genres     ARRAY<STRING> COMMENT 'declared genre interests',
    news_interest_tags  ARRAY<STRING> COMMENT 'cross-domain news interests',
    active_days_1d      INT,
    active_days_7d      INT,
    active_days_30d     INT,
    follow_rate         DOUBLE COMMENT 'historical follow rate',
    long_term_drama_ids ARRAY<STRING> COMMENT 'compressed long-term drama sequence',
    session_drama_ids   ARRAY<STRING> COMMENT 'current session drama sequence'
)
COMMENT 'user profile snapshot'
PARTITIONED BY (dt STRING)
STORED AS PARQUET;
