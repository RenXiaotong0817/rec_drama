-- Compressed sequence features. The raw episode sequence is noisy for a sparse
-- drama domain, so the model consumes a drama-level sequence plus progress.

INSERT OVERWRITE TABLE rec_drama_feat_user_seq_di PARTITION (dt = '${dt}')
WITH progress AS (
    SELECT
        p.user_id,
        p.drama_id,
        MAX(em.ep_no) AS progress_ep
    FROM rec_drama_ods_play_di p
    JOIN rec_drama_ods_episode_meta_df em
      ON p.episode_id = em.episode_id
     AND em.dt = '${dt}'
    WHERE p.dt = '${dt}'
      AND p.is_finish = 1
    GROUP BY p.user_id, p.drama_id
),
progress_map AS (
    SELECT
        user_id,
        str_to_map(concat_ws(',', collect_list(concat(drama_id, ':', cast(progress_ep AS STRING))))) AS progress_map
    FROM progress
    GROUP BY user_id
),
session AS (
    SELECT
        user_id,
        collect_list(drama_id) AS session_drama_ids,
        collect_list(episode_id) AS session_episode_ids
    FROM (
        SELECT
            user_id,
            drama_id,
            episode_id,
            row_number() OVER (PARTITION BY user_id ORDER BY ts DESC) AS rn
        FROM rec_drama_ods_expose_di
        WHERE dt = '${dt}'
    ) x
    WHERE rn <= 20
    GROUP BY user_id
)
SELECT
    up.user_id,
    COALESCE(s.session_drama_ids, array()) AS session_drama_ids,
    COALESCE(s.session_episode_ids, array()) AS session_episode_ids,
    up.long_term_drama_ids,
    COALESCE(pm.progress_map, map()) AS progress_map,
    size(COALESCE(s.session_drama_ids, array())) + size(up.long_term_drama_ids) AS seq_length
FROM rec_drama_ods_user_profile_df up
LEFT JOIN session s
  ON up.user_id = s.user_id
LEFT JOIN progress_map pm
  ON up.user_id = pm.user_id
WHERE up.dt = '${dt}';
