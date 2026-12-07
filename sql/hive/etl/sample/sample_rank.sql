-- Multi-task ranker sample for one day. Features are serialized so training can
-- validate the exact online feature schema instead of relying on column order.

INSERT OVERWRITE TABLE rec_drama_sample_rank_di PARTITION (dt = '${dt}')
SELECT
    d.exp_id AS sample_id,
    d.user_id,
    d.drama_id,
    d.episode_id,
    d.channel,
    d.pos,
    d.label_click,
    d.label_valid_play,
    d.label_finish,
    d.label_next_ep,
    CASE
        WHEN em.duration_ms < 70000 THEN 1
        WHEN em.duration_ms < 110000 THEN 2
        WHEN em.duration_ms < 150000 THEN 3
        ELSE 4
    END AS duration_bucket,
    to_json(named_struct(
        'active_days_7d', u.active_days_7d,
        'follow_rate', u.follow_rate,
        'declared_genres', u.declared_genres,
        'news_interest_tags', u.news_interest_tags,
        'recent_finish_cnt', u.recent_finish_cnt
    )) AS user_feature_json,
    to_json(named_struct(
        'genre', f.genre,
        'series_status', f.series_status,
        'online_days', f.online_days,
        'heat_prior', f.heat_prior,
        'ctr', f.ctr,
        'finish_rate', f.finish_rate,
        'is_new', f.is_new
    )) AS drama_feature_json,
    to_json(named_struct(
        'session_drama_ids', s.session_drama_ids,
        'long_term_drama_ids', s.long_term_drama_ids,
        'progress_map', s.progress_map
    )) AS seq_feature_json
FROM rec_drama_dwd_consume_di d
LEFT JOIN rec_drama_feat_user_di u
  ON d.user_id = u.user_id
 AND u.dt = '${dt}'
LEFT JOIN rec_drama_feat_drama_di f
  ON d.drama_id = f.drama_id
 AND f.dt = '${dt}'
LEFT JOIN rec_drama_feat_user_seq_di s
  ON d.user_id = s.user_id
 AND s.dt = '${dt}'
LEFT JOIN rec_drama_ods_episode_meta_df em
  ON d.episode_id = em.episode_id
 AND em.dt = '${dt}'
WHERE d.dt = '${dt}';
