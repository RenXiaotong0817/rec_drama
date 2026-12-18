package com.uc.drama.rec.service;

/**
 * 模块：Artifact 分配结果
 * 作用：标记本次请求用 stable 还是 canary，以及对应 version。
 */
public record ArtifactAssignment(String role, String version) {

    public static ArtifactAssignment stable(String version) {
        return new ArtifactAssignment("stable", version);
    }

    public static ArtifactAssignment canary(String version) {
        return new ArtifactAssignment("canary", version);
    }

    public boolean canary() {
        return "canary".equals(role);
    }
}
