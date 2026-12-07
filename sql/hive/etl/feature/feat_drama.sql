-- Daily drama feature snapshot with exposure and consumption rates.

INSERT OVERWRITE TABLE rec_drama_feat_drama_di PARTITION (dt = '${dt}')
WITH agg AS (
    SELECT
        drama_id,
        COUNT(1) AS expose_cnt,
        SUM(label_click) AS click_cnt,
        SUM(label_valid_play) AS valid_play_cnt,
        SUM(label_finish) AS finish_cnt,
        SUM(label_next_ep) AS next_ep_cnt
    FROM rec_drama_dwd_consume_di
    WHERE dt = '${dt}'
    GROUP BY drama_id
)
SELECT
    dm.drama_id,
    dm.title,
    dm.genre,
    dm.series_status,
    dm.online_time,
    datediff(to_date('${dt}', 'yyyyMMdd'), dm.online_time) AS online_days,
    dm.heat_prior,
    dm.episode_count,
    dm.is_new,
    COALESCE(a.expose_cnt, 0) AS expose_cnt,
    COALESCE(a.click_cnt, 0) AS click_cnt,
    COALESCE(a.valid_play_cnt, 0) AS valid_play_cnt,
    COALESCE(a.finish_cnt, 0) AS finish_cnt,
    COALESCE(a.next_ep_cnt, 0) AS next_ep_cnt,
    CASE WHEN COALESCE(a.expose_cnt, 0) = 0 THEN 0.0
         ELSE a.click_cnt / a.expose_cnt END AS ctr,
    CASE WHEN COALESCE(a.expose_cnt, 0) = 0 THEN 0.0
         ELSE a.valid_play_cnt / a.expose_cnt END AS valid_play_rate,
    CASE WHEN COALESCE(a.click_cnt, 0) = 0 THEN 0.0
         ELSE a.finish_cnt / a.click_cnt END AS finish_rate,
    CASE WHEN COALESCE(a.finish_cnt, 0) = 0 THEN 0.0
         ELSE a.next_ep_cnt / a.finish_cnt END AS next_ep_rate
FROM rec_drama_ods_drama_meta_df dm
LEFT JOIN agg a
  ON dm.drama_id = a.drama_id
WHERE dm.dt = '${dt}';
