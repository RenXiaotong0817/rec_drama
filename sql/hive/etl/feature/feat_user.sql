-- Daily user feature snapshot. Long-term genre affinity is derived from the
-- compressed drama sequence rather than the raw episode sequence.

INSERT OVERWRITE TABLE rec_drama_feat_user_di PARTITION (dt = '${dt}')
WITH recent AS (
    SELECT
        user_id,
        SUM(label_click) AS recent_click_cnt,
        SUM(label_valid_play) AS recent_valid_play_cnt,
        SUM(label_finish) AS recent_finish_cnt
    FROM rec_drama_dwd_consume_di
    WHERE dt = '${dt}'
    GROUP BY user_id
),
long_term_genres AS (
    SELECT
        up.user_id,
        collect_set(dm.genre) AS long_term_genres
    FROM rec_drama_ods_user_profile_df up
    LATERAL VIEW explode(up.long_term_drama_ids) t AS drama_id
    LEFT JOIN rec_drama_ods_drama_meta_df dm
      ON t.drama_id = dm.drama_id
     AND dm.dt = '${dt}'
    WHERE up.dt = '${dt}'
    GROUP BY up.user_id
)
SELECT
    up.user_id,
    up.active_days_1d,
    up.active_days_7d,
    up.active_days_30d,
    up.follow_rate,
    up.declared_genres,
    up.news_interest_tags,
    up.long_term_drama_ids,
    COALESCE(lg.long_term_genres, array()) AS long_term_genres,
    up.session_drama_ids,
    COALESCE(r.recent_click_cnt, 0) AS recent_click_cnt,
    COALESCE(r.recent_valid_play_cnt, 0) AS recent_valid_play_cnt,
    COALESCE(r.recent_finish_cnt, 0) AS recent_finish_cnt
FROM rec_drama_ods_user_profile_df up
LEFT JOIN recent r
  ON up.user_id = r.user_id
LEFT JOIN long_term_genres lg
  ON up.user_id = lg.user_id
WHERE up.dt = '${dt}';
