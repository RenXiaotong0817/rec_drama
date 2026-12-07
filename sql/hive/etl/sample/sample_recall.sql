-- Two-tower recall sample: valid-play positives plus unclicked exposure
-- negatives. Hard negatives are generated later by the trainer from same-genre
-- popular dramas to avoid overloading this SQL with training logic.

INSERT OVERWRITE TABLE rec_drama_sample_recall_di PARTITION (dt = '${dt}')
WITH base AS (
    SELECT
        d.exp_id,
        d.user_id,
        d.drama_id,
        d.episode_id,
        d.label_valid_play,
        d.label_click,
        to_json(named_struct(
            'declared_genres', u.declared_genres,
            'news_interest_tags', u.news_interest_tags,
            'active_days_30d', u.active_days_30d,
            'follow_rate', u.follow_rate
        )) AS user_feature_json,
        to_json(named_struct(
            'genre', f.genre,
            'heat_prior', f.heat_prior,
            'online_days', f.online_days,
            'is_new', f.is_new
        )) AS item_feature_json
    FROM rec_drama_dwd_consume_di d
    LEFT JOIN rec_drama_feat_user_di u
      ON d.user_id = u.user_id
     AND u.dt = '${dt}'
    LEFT JOIN rec_drama_feat_drama_di f
      ON d.drama_id = f.drama_id
     AND f.dt = '${dt}'
    WHERE d.dt = '${dt}'
)
SELECT
    concat(exp_id, '_pos') AS sample_id,
    user_id,
    drama_id,
    episode_id,
    1 AS label,
    'none' AS negative_type,
    user_feature_json,
    item_feature_json
FROM base
WHERE label_valid_play = 1

UNION ALL

SELECT
    concat(exp_id, '_neg') AS sample_id,
    user_id,
    drama_id,
    episode_id,
    0 AS label,
    'exposure_unclicked' AS negative_type,
    user_feature_json,
    item_feature_json
FROM base
WHERE label_click = 0;
