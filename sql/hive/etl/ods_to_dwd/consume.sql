-- Build exposure-centered consumption facts for one day.
-- Run with: spark-sql --hivevar dt=20261203 -f consume.sql

INSERT OVERWRITE TABLE rec_drama_dwd_consume_di PARTITION (dt = '${dt}')
WITH finished AS (
    SELECT
        p.user_id,
        p.drama_id,
        MAX(em.ep_no) AS max_finished_ep
    FROM rec_drama_ods_play_di p
    JOIN rec_drama_ods_episode_meta_df em
      ON p.episode_id = em.episode_id
     AND em.dt = '${dt}'
    WHERE p.dt = '${dt}'
      AND p.is_finish = 1
    GROUP BY p.user_id, p.drama_id
)
SELECT
    e.exp_id,
    e.user_id,
    e.drama_id,
    e.episode_id,
    e.channel,
    e.pos,
    e.ts,
    COALESCE(p.play_duration_ms, 0) AS play_duration_ms,
    CASE WHEN p.exp_id IS NULL THEN 0 ELSE 1 END AS label_click,
    COALESCE(p.is_valid_play, 0) AS label_valid_play,
    COALESCE(p.is_finish, 0) AS label_finish,
    COALESCE(p.is_next_ep, 0) AS label_next_ep,
    CASE WHEN COALESCE(up.active_days_30d, 0) <= 2 THEN 1 ELSE 0 END AS is_cold_user,
    COALESCE(dm.is_new, 0) AS is_new_drama,
    CASE WHEN em.ep_no = f.max_finished_ep + 1 THEN 1 ELSE 0 END AS same_drama_next,
    COALESCE(f.max_finished_ep, 0) AS progress_ep
FROM rec_drama_ods_expose_di e
LEFT JOIN rec_drama_ods_play_di p
  ON e.exp_id = p.exp_id
 AND p.dt = '${dt}'
LEFT JOIN rec_drama_ods_episode_meta_df em
  ON e.episode_id = em.episode_id
 AND em.dt = '${dt}'
LEFT JOIN rec_drama_ods_drama_meta_df dm
  ON e.drama_id = dm.drama_id
 AND dm.dt = '${dt}'
LEFT JOIN rec_drama_ods_user_profile_df up
  ON e.user_id = up.user_id
 AND up.dt = '${dt}'
LEFT JOIN finished f
  ON e.user_id = f.user_id
 AND e.drama_id = f.drama_id
WHERE e.dt = '${dt}';
