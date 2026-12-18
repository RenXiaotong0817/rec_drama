// Package config 绑定 rec.* 配置并支持环境变量覆盖。
//
// 模块：运行配置
// 作用：与 Java 版 RecProperties + application.yml 同语义；缺失时给默认值。
package config

import (
	"os"
	"strconv"
	"strings"

	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/yamlmini"
)

// Config 是服务配置。
type Config struct {
	Addr               string
	DataDir            string
	ArtifactsDir       string
	ExperimentConfig   string
	AdminToken         string
	TotalTimeoutMs     int
	RecallTimeoutMs    int
	RecallThreads      int
	DefaultRecallQuota int
	PrerankLimit       int
	RankLimit          int
	DefaultPageSize    int
	MaxPerGenre        int
	MaxNewDramaSlots   int
	BlacklistDramas    []string
}

// Default 返回默认配置。
func Default() Config {
	return Config{
		Addr: ":8080", DataDir: "./data/seed", ArtifactsDir: "./artifacts",
		ExperimentConfig: "./conf/local/exp_layers.yaml", AdminToken: "local-admin-token",
		TotalTimeoutMs: 120, RecallTimeoutMs: 40, RecallThreads: 8, DefaultRecallQuota: 30,
		PrerankLimit: 240, RankLimit: 120, DefaultPageSize: 10, MaxPerGenre: 3,
		MaxNewDramaSlots: 3, BlacklistDramas: []string{},
	}
}

// Load 读取 application.yml 并套用环境变量。
func Load(path string) Config {
	cfg := Default()
	if root, err := yamlmini.ParseFile(path); err == nil {
		server := yamlmini.Map(root, "server")
		if port := yamlmini.String(server, "port"); port != "" {
			cfg.Addr = ":" + expand(port)
		}
		rec := yamlmini.Map(root, "rec")
		applyStrings(rec, &cfg)
		applyInts(rec, &cfg)
	}
	applyEnv(&cfg)
	return cfg
}

// expand 支持 Spring 风格的 ${NAME:default} / ${NAME} 占位。
func expand(value string) string {
	for {
		start := strings.Index(value, "${")
		if start < 0 {
			return value
		}
		end := strings.Index(value[start:], "}")
		if end < 0 {
			return value
		}
		end += start
		inner := value[start+2 : end]
		name, fallback := inner, ""
		if idx := strings.Index(inner, ":"); idx >= 0 {
			name, fallback = inner[:idx], inner[idx+1:]
		}
		replacement := os.Getenv(name)
		if replacement == "" {
			replacement = fallback
		}
		value = value[:start] + replacement + value[end+1:]
	}
}

func applyStrings(rec map[string]any, cfg *Config) {
	if v := yamlmini.String(rec, "data-dir"); v != "" {
		cfg.DataDir = expand(v)
	}
	if v := yamlmini.String(rec, "artifacts-dir"); v != "" {
		cfg.ArtifactsDir = expand(v)
	}
	if v := yamlmini.String(rec, "experiment-config"); v != "" {
		cfg.ExperimentConfig = expand(v)
	}
	if v := yamlmini.String(rec, "admin-token"); v != "" {
		cfg.AdminToken = expand(v)
	}
	if list := yamlmini.Strings(rec, "blacklist-dramas"); len(list) > 0 {
		cfg.BlacklistDramas = list
	}
}

func applyInts(rec map[string]any, cfg *Config) {
	pairs := []struct {
		key    string
		target *int
	}{
		{"total-timeout-ms", &cfg.TotalTimeoutMs},
		{"recall-timeout-ms", &cfg.RecallTimeoutMs},
		{"recall-threads", &cfg.RecallThreads},
		{"default-recall-quota", &cfg.DefaultRecallQuota},
		{"prerank-limit", &cfg.PrerankLimit},
		{"rank-limit", &cfg.RankLimit},
		{"default-page-size", &cfg.DefaultPageSize},
		{"max-per-genre", &cfg.MaxPerGenre},
		{"max-new-drama-slots", &cfg.MaxNewDramaSlots},
	}
	for _, pair := range pairs {
		if value := yamlmini.Int(rec, pair.key); value > 0 {
			*pair.target = value
		}
	}
}

func applyEnv(cfg *Config) {
	if v := os.Getenv("SERVER_PORT"); v != "" {
		cfg.Addr = ":" + v
	}
	envString("REC_DATA_DIR", &cfg.DataDir)
	envString("REC_ARTIFACTS_DIR", &cfg.ArtifactsDir)
	envString("REC_EXPERIMENT_CONFIG", &cfg.ExperimentConfig)
	envString("REC_ADMIN_TOKEN", &cfg.AdminToken)
	envInt("REC_TOTAL_TIMEOUT_MS", &cfg.TotalTimeoutMs)
	envInt("REC_RECALL_TIMEOUT_MS", &cfg.RecallTimeoutMs)
	envInt("REC_RECALL_THREADS", &cfg.RecallThreads)
}

func envString(key string, target *string) {
	if v := os.Getenv(key); v != "" {
		*target = v
	}
}

func envInt(key string, target *int) {
	if v := os.Getenv(key); v != "" {
		if parsed, err := strconv.Atoi(v); err == nil && parsed > 0 {
			*target = parsed
		}
	}
}
