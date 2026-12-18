// Package experiment 实现按 user_id 稳定分层的实验配置。
//
// 模块：实验分桶
// 作用：与 Java ExperimentService 对齐：Java String.hashCode 分桶、权重/配额下发。
package experiment

import (
	"os"
	"strings"
	"sync"

	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/artifact"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/yamlmini"
)

// Bucket 是一个实验桶。
type Bucket struct {
	Traffic float64
	Weights map[string]float64
	Quotas  map[string]int
	Params  map[string]any
}

// Layer 是一层实验。
type Layer struct {
	Salt    string
	Buckets map[string]*Bucket
}

type config struct {
	version string
	layers  map[string]*Layer
}

// Selection 是单次请求命中的实验。
type Selection struct {
	ExpBucket    string
	LayerBuckets map[string]string
	RankWeights  map[string]float64
	RecallQuotas map[string]int
	Params       map[string]any
}

// UseDecisionModel 是否启用决策融合模型。
func (s Selection) UseDecisionModel() bool {
	value, ok := s.Params["use_decision_model"]
	if !ok {
		return false
	}
	switch typed := value.(type) {
	case bool:
		return typed
	case string:
		return strings.EqualFold(strings.TrimSpace(typed), "true")
	case int:
		return typed != 0
	case float64:
		return typed != 0
	}
	return false
}

// Service 持有实验配置。
type Service struct {
	mu   sync.RWMutex
	path string
	cfg  config
}

// DefaultWeights 默认融合权重。
func DefaultWeights() map[string]float64 {
	return map[string]float64{"click": 0.25, "valid_play": 0.30, "finish": 0.25, "next_ep": 0.20}
}

// DefaultQuotas 默认召回配额。
func DefaultQuotas() map[string]int {
	return map[string]int{"popular": 30, "genre": 30, "vector": 30, "i2i": 20, "exploration": 12, "generative": 4}
}

// New 创建实验服务（未加载时使用默认配置）。
func New(path string) *Service {
	return &Service{path: path, cfg: defaultConfig()}
}

// Reload 从文件重新加载。
func (s *Service) Reload() {
	root, err := yamlmini.ParseFile(s.path)
	if err != nil {
		s.mu.Lock()
		s.cfg = defaultConfig()
		s.mu.Unlock()
		return
	}
	s.mu.Lock()
	s.cfg = parseConfig(root)
	s.mu.Unlock()
}

// Version 配置版本。
func (s *Service) Version() string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.cfg.version
}

// LayerCount 层数。
func (s *Service) LayerCount() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.cfg.layers)
}

// Select 按用户分桶。
func (s *Service) Select(userID string) Selection {
	s.mu.RLock()
	defer s.mu.RUnlock()
	rank := s.bucket(userID, "rank_fusion")
	recall := s.bucket(userID, "recall_quota")
	weights := rank.bucket.Weights
	if len(weights) == 0 {
		weights = DefaultWeights()
	}
	quotas := recall.bucket.Quotas
	if len(quotas) == 0 {
		quotas = DefaultQuotas()
	}
	return Selection{
		ExpBucket:    "rank_fusion=" + rank.name + ";recall_quota=" + recall.name,
		LayerBuckets: map[string]string{"rank_fusion": rank.name, "recall_quota": recall.name},
		RankWeights:  weights,
		RecallQuotas: quotas,
		Params:       rank.bucket.Params,
	}
}

type bucketHit struct {
	name   string
	bucket *Bucket
}

func (s *Service) bucket(userID, layerName string) bucketHit {
	layer := s.cfg.layers[layerName]
	if layer == nil || len(layer.Buckets) == 0 {
		fallback := &Bucket{Traffic: 1.0, Weights: map[string]float64{}, Quotas: map[string]int{}, Params: map[string]any{}}
		switch layerName {
		case "rank_fusion":
			fallback.Weights = DefaultWeights()
		case "recall_quota":
			fallback.Quotas = DefaultQuotas()
		}
		return bucketHit{name: "A", bucket: fallback}
	}
	// Java: Math.floorMod((userId + "|" + salt).hashCode(), 10_000) / 10_000.0
	percentile := float64(artifact.JavaFloorMod(artifact.JavaHash(userID+"|"+layer.Salt), 10000)) / 10000.0
	cumulative := 0.0
	names := layerOrder(layer)
	var last bucketHit
	for _, name := range names {
		bucket := layer.Buckets[name]
		last = bucketHit{name: name, bucket: bucket}
		cumulative += bucket.Traffic
		if percentile < cumulative {
			return bucketHit{name: name, bucket: bucket}
		}
	}
	if last.bucket == nil {
		last.bucket = &Bucket{Traffic: 1.0, Weights: map[string]float64{}, Quotas: map[string]int{}, Params: map[string]any{}}
	}
	return last
}

// layerOrder 保持 YAML 中的键顺序（映射解析后有序保存需要额外信息，这里按名排序即可稳定）。
func layerOrder(layer *Layer) []string {
	names := make([]string, 0, len(layer.Buckets))
	for name := range layer.Buckets {
		names = append(names, name)
	}
	// A/B 保持字典序即可匹配本地配置（A 先于 B）。
	for i := 1; i < len(names); i++ {
		for j := i; j > 0 && names[j] < names[j-1]; j-- {
			names[j], names[j-1] = names[j-1], names[j]
		}
	}
	return names
}

func parseConfig(root map[string]any) config {
	cfg := config{version: yamlmini.String(root, "version"), layers: map[string]*Layer{}}
	layers := yamlmini.Map(root, "layers")
	for name, raw := range layers {
		layerMap, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		layer := &Layer{Salt: yamlmini.String(layerMap, "salt"), Buckets: map[string]*Bucket{}}
		if layer.Salt == "" {
			layer.Salt = "default"
		}
		buckets := yamlmini.Map(layerMap, "buckets")
		for bucketName, rawBucket := range buckets {
			bucketMap, ok := rawBucket.(map[string]any)
			if !ok {
				continue
			}
			layer.Buckets[bucketName] = &Bucket{
				Traffic: yamlmini.Float(bucketMap, "traffic"),
				Weights: floatMap(yamlmini.Map(bucketMap, "weights")),
				Quotas:  intMap(yamlmini.Map(bucketMap, "quotas")),
				Params:  yamlmini.Map(bucketMap, "params"),
			}
		}
		cfg.layers[name] = layer
	}
	if cfg.version == "" {
		cfg.version = "unknown"
	}
	return cfg
}

func floatMap(source map[string]any) map[string]float64 {
	out := map[string]float64{}
	for key, value := range source {
		switch typed := value.(type) {
		case int:
			out[key] = float64(typed)
		case float64:
			out[key] = typed
		}
	}
	return out
}

func intMap(source map[string]any) map[string]int {
	out := map[string]int{}
	for key, value := range source {
		switch typed := value.(type) {
		case int:
			out[key] = typed
		case float64:
			out[key] = int(typed)
		}
	}
	return out
}

func defaultConfig() config {
	rankBuckets := map[string]*Bucket{
		"A": {Traffic: 0.5, Weights: DefaultWeights(), Quotas: map[string]int{}, Params: map[string]any{}},
		"B": {Traffic: 0.5, Weights: DefaultWeights(), Quotas: map[string]int{}, Params: map[string]any{"use_decision_model": true}},
	}
	recallBuckets := map[string]*Bucket{
		"A": {Traffic: 0.5, Weights: map[string]float64{}, Quotas: DefaultQuotas(), Params: map[string]any{}},
		"B": {Traffic: 0.5, Weights: map[string]float64{}, Quotas: map[string]int{
			"popular": 24, "genre": 28, "vector": 38, "i2i": 22, "exploration": 18, "generative": 4,
		}, Params: map[string]any{}},
	}
	return config{version: "local-default", layers: map[string]*Layer{
		"rank_fusion":  {Salt: "rank_fusion_v1", Buckets: rankBuckets},
		"recall_quota": {Salt: "recall_quota_v1", Buckets: recallBuckets},
	}}
}

// Exists 判断配置文件是否存在（测试辅助）。
func Exists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}
