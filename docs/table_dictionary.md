# 表字典

所有表按 `dt=yyyyMMdd` 分区。生产为 Hive/Parquet，本地为同结构 CSV。

## ODS

### rec_drama_ods_expose_di

| 字段 | 类型 | 说明 |
|------|------|------|
| exp_id | STRING | 曝光请求 ID |
| user_id | STRING | 用户 ID |
| drama_id | STRING | 剧 ID |
| episode_id | STRING | 集 ID |
| channel | STRING | feed/search/push/topic |
| pos | INT | 请求内位置 |
| ts | TIMESTAMP | 曝光时间 |

### rec_drama_ods_play_di

| 字段 | 类型 | 说明 |
|------|------|------|
| exp_id | STRING | 曝光请求 ID |
| user_id | STRING | 用户 ID |
| drama_id | STRING | 剧 ID |
| episode_id | STRING | 集 ID |
| play_duration_ms | BIGINT | 播放时长 |
| is_valid_play | INT | 有效播放 |
| is_finish | INT | 完播 |
| is_next_ep | INT | 续播下一集 |
| ts | TIMESTAMP | 播放时间 |

### rec_drama_ods_user_profile_df

| 字段 | 类型 | 说明 |
|------|------|------|
| user_id | STRING | 用户 ID |
| gender | STRING | F/M/U |
| age_bucket | STRING | 年龄段 |
| city_level | STRING | 城市层级 |
| declared_genres | ARRAY<STRING> | 声明题材兴趣 |
| news_interest_tags | ARRAY<STRING> | 跨域资讯兴趣 |
| active_days_1d/7d/30d | INT | 活跃天数 |
| follow_rate | DOUBLE | 历史追更率 |
| long_term_drama_ids | ARRAY<STRING> | 长期压缩剧序列 |
| session_drama_ids | ARRAY<STRING> | 当前 session 剧序列 |

## DWD

### rec_drama_dwd_consume_di

曝光粒度的消费事实。标签字段：

- `label_click`
- `label_valid_play`
- `label_finish`
- `label_next_ep`
- `play_duration_ms`

诊断字段：

- `is_cold_user`
- `is_new_drama`
- `same_drama_next`
- `progress_ep`
- `channel` / `pos`

## 特征

### rec_drama_feat_user_di

- 活跃度：`active_days_1d/7d/30d`
- 长期偏好：`long_term_drama_ids`、`long_term_genres`
- 短期序列：`session_drama_ids`
- 当日反馈：`recent_click_cnt`、`recent_valid_play_cnt`、`recent_finish_cnt`

### rec_drama_feat_drama_di

- 内容：`genre`、`series_status`、`episode_count`
- 供给：`online_days`、`is_new`、`heat_prior`
- 效果：`expose_cnt`、`click_cnt`、`valid_play_cnt`、`finish_cnt`、`next_ep_cnt`
- 比率：`ctr`、`valid_play_rate`、`finish_rate`、`next_ep_rate`

### rec_drama_feat_user_seq_di

- `session_drama_ids` / `session_episode_ids`
- `long_term_drama_ids`
- `progress_map`
- `seq_length`

## 样本

### rec_drama_sample_rank_di

精排多任务样本。标签与特征分离，特征序列化为：

- `user_feature_json`
- `drama_feature_json`
- `seq_feature_json`

### rec_drama_sample_recall_di

双塔样本：

- `label`：1 正、0 负
- `negative_type`：`in_batch` / `hard` / `genre_hard` / `exposure_unclicked`

## 指标口径

| 指标 | 口径 |
|------|------|
| UV | 当日进入短剧消费的去重用户 |
| 人均有效时长 | `sum(play_duration_ms where is_valid_play=1)` / UV |
| 完播率 | `sum(is_finish)` / `sum(label_click)` |
| 续播率 | `sum(is_next_ep)` / `sum(is_finish)` |
| 分发效率 | `sum(is_valid_play)` / `sum(expose)` |
| 剧留存 | 当日消费剧在 D+1 仍有有效播放的比例 |
