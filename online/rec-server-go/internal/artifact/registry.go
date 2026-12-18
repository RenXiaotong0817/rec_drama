// Package artifact 管理 artifacts/current 指针与 stable/canary 版本。
//
// 模块：发布产物注册表
// 作用：与 Java ArtifactRegistry 对齐：读 current/canary/canary_traffic，按用户稳定分流。
package artifact

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
)

const canarySalt = "canary_v1"

// Registry 持有当前 artifact 版本信息。
type Registry struct {
	mu            sync.RWMutex
	root          string
	modelVersion  string
	indexVersion  string
	canaryVersion string
	canaryTraffic int
	manifest      map[string]any
	metrics       VersionSink
}

// VersionSink 接收版本标签（用于指标）。
type VersionSink interface{ SetArtifactVersions(stable, canary string) }

// New 创建注册表。
func New(root string, sink VersionSink) *Registry {
	return &Registry{root: root, modelVersion: "mock-0.1.0", indexVersion: "local-index", metrics: sink}
}

// Reload 重新读取指针。
func (r *Registry) Reload() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	currentPath := filepath.Join(r.root, "current")
	version, err := readText(currentPath)
	if err != nil {
		r.canaryVersion, r.canaryTraffic = "", 0
		if r.metrics != nil {
			r.metrics.SetArtifactVersions(r.modelVersion, "")
		}
		return fmt.Errorf("artifact pointer not found at %s: %w", currentPath, err)
	}
	if strings.TrimSpace(version) == "" {
		return nil
	}
	manifest, _ := readJSON(filepath.Join(r.root, version, "manifest.json"))
	index := "local-index"
	if manifest != nil {
		if v, ok := manifest["index_version"].(string); ok && v != "" {
			index = v
		}
	}
	r.modelVersion = version
	r.indexVersion = index
	r.manifest = manifest

	canary, _ := readText(filepath.Join(r.root, "canary"))
	traffic := readTraffic(filepath.Join(r.root, "canary_traffic"))
	if canary == "" || traffic <= 0 || !isDir(filepath.Join(r.root, canary)) {
		r.canaryVersion, r.canaryTraffic = "", 0
	} else {
		if traffic > 100 {
			traffic = 100
		}
		r.canaryVersion, r.canaryTraffic = canary, traffic
	}
	if r.metrics != nil {
		r.metrics.SetArtifactVersions(r.modelVersion, r.canaryVersion)
	}
	return nil
}

// Assignment 标明本次请求走 stable 还是 canary。
type Assignment struct {
	Role    string
	Version string
}

// Assign 按用户稳定分流。
func (r *Registry) Assign(userID string) Assignment {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.canaryTraffic <= 0 || r.canaryVersion == "" {
		return Assignment{Role: "stable", Version: r.modelVersion}
	}
	bucket := javaFloorMod(javaHash(userID+"|"+canarySalt), 100)
	if bucket < int32(r.canaryTraffic) {
		return Assignment{Role: "canary", Version: r.canaryVersion}
	}
	return Assignment{Role: "stable", Version: r.modelVersion}
}

// Version 当前 stable 版本。
func (r *Registry) Version() string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.modelVersion
}

// IndexVersion 当前索引版本。
func (r *Registry) IndexVersion() string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.indexVersion
}

// CanaryVersion 灰度版本（空表示无灰度）。
func (r *Registry) CanaryVersion() string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.canaryVersion
}

// CanaryTraffic 灰度流量百分比。
func (r *Registry) CanaryTraffic() int {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.canaryTraffic
}

// VersionInfo 输出 /api/v1/version 的 artifact 部分。
func (r *Registry) VersionInfo() map[string]any {
	r.mu.RLock()
	defer r.mu.RUnlock()
	build := map[string]any{}
	if r.manifest != nil {
		if raw, ok := r.manifest["build"].(map[string]any); ok {
			build = raw
		}
	}
	info := map[string]any{
		"service":          "rec-server-go",
		"artifact_version": r.modelVersion,
		"index_version":    r.indexVersion,
		"git_sha":          stringOr(build, "git_sha", "unknown"),
		"build_id":         stringOr(build, "build_id", "unknown"),
		"stable_version":   r.modelVersion,
		"canary_traffic":   r.canaryTraffic,
	}
	if r.canaryVersion != "" {
		info["canary_version"] = r.canaryVersion
	}
	if sha, ok := build["data_manifest_sha256"]; ok {
		info["data_manifest_sha256"] = sha
	}
	return info
}

func stringOr(m map[string]any, key, fallback string) string {
	if v, ok := m[key].(string); ok && v != "" {
		return v
	}
	return fallback
}

func readText(path string) (string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(raw)), nil
}

func readTraffic(path string) int {
	raw, err := readText(path)
	if err != nil || raw == "" {
		return 0
	}
	value, err := strconv.Atoi(raw)
	if err != nil || value < 0 {
		return 0
	}
	return value
}

func isDir(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.IsDir()
}

func readJSON(path string) (map[string]any, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	parsed := map[string]any{}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return nil, err
	}
	return parsed, nil
}

// javaHash 复刻 Java String.hashCode（UTF-16 code unit，int32 溢出）。
func javaHash(value string) int32 {
	var hash int32
	for _, r := range []rune(value) {
		if r <= 0xFFFF {
			hash = 31*hash + int32(uint16(r))
			continue
		}
		// 增补平面按 UTF-16 代理对参与计算。
		r -= 0x10000
		high := 0xD800 + (r >> 10)
		low := 0xDC00 + (r & 0x3FF)
		hash = 31*hash + int32(uint16(high))
		hash = 31*hash + int32(uint16(low))
	}
	return hash
}

func javaFloorMod(value int32, mod int32) int32 {
	rem := value % mod
	if rem < 0 {
		rem += mod
	}
	return rem
}

// JavaHash 导出供分桶复用。
func JavaHash(value string) int32 { return javaHash(value) }

// JavaFloorMod 导出供分桶复用。
func JavaFloorMod(value, mod int32) int32 { return javaFloorMod(value, mod) }
