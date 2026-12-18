package com.uc.drama.rec.api;

/**
 * 模块：推荐请求 DTO
 * 作用：user_id/channel/limit/debug 等入参。
 */
public record RecommendRequest(
        String userId,
        String channel,
        String device,
        Integer limit,
        String cursor,
        Boolean debug
) {
}
