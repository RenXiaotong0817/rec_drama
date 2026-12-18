// Package service 编排 实验 → 特征 → 召回 → 粗排 → 精排 → 重排。
//
// 模块：推荐主链路
// 作用：与 Java RecommendationService 对齐；单路失败走降级，不拖垮整次请求。
package service

import (
	"crypto/rand"
	"encoding/hex"
	"math"
	"strings"
	"time"

	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/artifact"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/config"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/experiment"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/feature"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/metrics"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/prerank"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/rank"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/recall"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/rerank"
)

// Request 推荐请求。
type Request struct {
	UserID  string `json:"user_id"`
	Channel string `json:"channel"`
	Device  string `json:"device"`
	Limit   *int   `json:"limit"`
	Cursor  string `json:"cursor"`
	Debug   *bool  `json:"debug"`
}

// Item 推荐结果条目。
type Item struct {
	DramaID    string             `json:"drama_id"`
	DramaTitle string             `json:"drama_title"`
	Genre      string             `json:"genre"`
	EpisodeID  string             `json:"episode_id"`
	EpisodeNo  int                `json:"episode_no"`
	Score      float64            `json:"score"`
	RecallTags []string           `json:"recall_tags"`
	RankScores map[string]float64 `json:"rank_scores"`
}

// DebugInfo 调试信息。
type DebugInfo struct {
	LatencyMs      int64              `json:"latency_ms"`
	RecallSizes    map[string]int     `json:"recall_sizes"`
	RecallMaxMs    int64              `json:"recall_max_latency_ms"`
	PrerankMs      int64              `json:"prerank_ms"`
	RankMs         int64              `json:"rank_ms"`
	RerankMs       int64              `json:"rerank_ms"`
	RankWeights    map[string]float64 `json:"rank_weights"`
	ExpVersion     string             `json:"experiment_version"`
	TotalTimeoutMs int                `json:"total_timeout_ms"`
}

// Response 推荐响应。
type Response struct {
	TraceID        string            `json:"trace_id"`
	ExpBucket      string            `json:"exp_bucket"`
	ExpBuckets     map[string]string `json:"exp_buckets"`
	ModelVersion   string            `json:"model_version"`
	ArtifactRole   string            `json:"artifact_role"`
	Items          []Item            `json:"items"`
	DegradeFlag    bool              `json:"degrade_flag"`
	DegradeReasons []string          `json:"degrade_reasons"`
	Debug          *DebugInfo        `json:"debug,omitempty"`
}

// Recommender 持有所有组件。
type Recommender struct {
	cfg          config.Config
	registry     *artifact.Registry
	features     *feature.LocalStore
	artFeature   *feature.ArtifactStore
	cache        *feature.Cache
	experiments  *experiment.Service
	holder       *recall.IndexHolder
	generative   *recall.GenerativeClient
	orchestrator *recall.Orchestrator
	prerank      *prerank.Service
	rank         *rank.Service
	rerank       *rerank.Service
	metrics      metrics.Facade
}

// New 构建并加载全部组件。
func New(cfg config.Config, m metrics.Facade) (*Recommender, error) {
	registry := artifact.New(cfg.ArtifactsDir, m)
	cache := feature.NewCache(1024)
	localStore := feature.NewLocalStore(cfg.DataDir)
	artStore := feature.NewArtifactStore(cfg.ArtifactsDir, cache, registry)
	exp := experiment.New(cfg.ExperimentConfig)
	holder := recall.NewIndexHolder(cfg.ArtifactsDir, registry)
	generative := recall.NewGenerativeClient(cfg.ArtifactsDir, registry)
	orchestrator := recall.NewOrchestrator(holder, generative, cfg.DefaultRecallQuota, cfg.RecallTimeoutMs)
	onlineModel := rank.NewOnlineModel(cfg.ArtifactsDir, registry, artStore)
	fusion := rank.NewDecisionFusion(cfg.ArtifactsDir, registry)
	ranker := rank.NewService(cfg.RankLimit, onlineModel, fusion, registry)
	recommender := &Recommender{
		cfg: cfg, registry: registry, features: localStore, artFeature: artStore, cache: cache,
		experiments: exp, holder: holder, generative: generative, orchestrator: orchestrator,
		prerank: prerank.New(cfg.PrerankLimit, cfg.BlacklistDramas),
		rank:    ranker, rerank: rerank.New(cfg.MaxPerGenre, cfg.MaxNewDramaSlots), metrics: m,
	}
	if err := recommender.Bootstrap(); err != nil {
		return nil, err
	}
	return recommender, nil
}

// Bootstrap 首次加载。
func (r *Recommender) Bootstrap() error {
	_ = r.registry.Reload()
	r.experiments.Reload()
	if err := r.features.Reload(); err != nil {
		return err
	}
	r.ReloadModels()
	return nil
}

// ReloadModels 重载 artifact 相关组件。
func (r *Recommender) ReloadModels() {
	r.cache.Clear()
	r.artFeature.Reload()
	r.holder.Reload()
	r.rank.ReloadModel()
	r.rank.ReloadFusion()
	r.generative.Reload()
}

// Reload 全量热加载（admin 接口）。
func (r *Recommender) Reload() error {
	if err := r.registry.Reload(); err != nil {
		return err
	}
	r.experiments.Reload()
	if err := r.features.Reload(); err != nil {
		return err
	}
	r.ReloadModels()
	return nil
}

// Recommend 主链路。
func (r *Recommender) Recommend(req Request) (Response, error) {
	start := time.Now()
	userID := strings.TrimSpace(req.UserID)
	if userID == "" {
		return Response{}, &BadRequest{Message: "user_id is required"}
	}
	channel := req.Channel
	if strings.TrimSpace(channel) == "" {
		channel = "feed"
	}
	limit := r.clampLimit(req.Limit)

	snapshot := r.features.Snapshot()
	user := snapshot.UserOrAnonymous(userID)
	experimentSelection := r.experiments.Select(userID)
	assignment := r.registry.Assign(userID)

	degradeReasons := []string{}
	if !snapshot.HasUser(userID) {
		degradeReasons = append(degradeReasons, "user_profile_miss")
	}
	if r.rank.ModelFallback() {
		degradeReasons = append(degradeReasons, "rank_model_fallback")
	}

	recallStart := time.Now()
	recallResult := r.orchestrator.Recall(user, snapshot, experimentSelection.RecallQuotas, channel, assignment.Version)
	degradeReasons = append(degradeReasons, recallResult.DegradeReasons...)
	recallDone := time.Now()

	candidates := r.prerank.Build(recallResult.Channels, user, snapshot)
	prerankDone := time.Now()

	if len(candidates) == 0 {
		degradeReasons = append(degradeReasons, "empty_after_prerank")
		fallback := r.orchestrator.PopularFallback(user, snapshot, r.cfg.RankLimit, channel)
		candidates = r.prerank.Build(fallback.Channels, user, snapshot)
		recallResult.Channels = append(recallResult.Channels, fallback.Channels...)
		recallResult.DegradeReasons = append(recallResult.DegradeReasons, fallback.DegradeReasons...)
	}

	ranked := r.rank.Rank(candidates, user, snapshot, experimentSelection.RankWeights, channel, experimentSelection.UseDecisionModel())
	rankDone := time.Now()
	finalCandidates := r.rerank.Rerank(ranked, limit)
	rerankDone := time.Now()

	if len(finalCandidates) == 0 {
		degradeReasons = append(degradeReasons, "empty_after_rerank")
	}

	items := make([]Item, 0, len(finalCandidates))
	for _, candidate := range finalCandidates {
		score := math.Round(candidate.FinalScore*10000) / 10000
		items = append(items, Item{
			DramaID: candidate.Drama.ID, DramaTitle: candidate.Drama.Title, Genre: candidate.Drama.Genre,
			EpisodeID: candidate.Episode.ID, EpisodeNo: candidate.Episode.EpNo, Score: score,
			RecallTags: candidate.RecallTags, RankScores: candidate.RankScores,
		})
	}

	totalLatencyMs := time.Since(start).Milliseconds()
	degraded := len(degradeReasons) > 0
	r.metrics.Record(totalLatencyMs, degraded, len(items) == 0, channel, experimentSelection.LayerBuckets["rank_fusion"])

	var debug *DebugInfo
	if req.Debug != nil && *req.Debug {
		debug = &DebugInfo{
			LatencyMs: totalLatencyMs, RecallSizes: recallResult.Sizes(),
			RecallMaxMs: recallResult.MaxLatencyMs(),
			PrerankMs:   prerankDone.Sub(recallDone).Milliseconds(),
			RankMs:      rankDone.Sub(prerankDone).Milliseconds(),
			RerankMs:    rerankDone.Sub(rankDone).Milliseconds(),
			RankWeights: experimentSelection.RankWeights,
			ExpVersion:  r.experiments.Version(), TotalTimeoutMs: r.cfg.TotalTimeoutMs,
		}
	}

	_ = recallStart
	return Response{
		TraceID: newTraceID(), ExpBucket: experimentSelection.ExpBucket,
		ExpBuckets: experimentSelection.LayerBuckets, ModelVersion: assignment.Version,
		ArtifactRole: assignment.Role, Items: items, DegradeFlag: degraded,
		DegradeReasons: degradeReasons, Debug: debug,
	}, nil
}

// Health 健康检查体。
func (r *Recommender) Health() map[string]any {
	snapshot := r.features.Snapshot()
	rankReady, rankFallback, rankSource, rankVersion, _, _ := r.rank.ModelStatus()
	fsReady, fsFallback, fsSource, fsVersion, fsAsOf, _ := r.artFeature.Status()
	indexReady, indexFallback, indexType, indexVersion, _, _ := r.holder.Status()
	return map[string]any{
		"status":                 "UP",
		"model_version":          r.registry.Version(),
		"index_version":          r.registry.IndexVersion(),
		"experiment_version":     r.experiments.Version(),
		"rank_model_version":     rankVersion,
		"rank_model_source":      rankSource,
		"rank_model_fallback":    rankFallback || !rankReady,
		"feature_store_version":  fsVersion,
		"feature_store_source":   fsSource,
		"feature_store_fallback": fsFallback || !fsReady,
		"feature_store_as_of":    fsAsOf,
		"index_type":             indexType,
		"vector_index_version":   indexVersion,
		"index_fallback":         indexFallback || !indexReady,
		"stable_version":         r.registry.Version(),
		"canary_version":         nullable(r.registry.CanaryVersion()),
		"canary_traffic":         r.registry.CanaryTraffic(),
		"users":                  snapshot.UserCount(),
		"dramas":                 snapshot.DramaCount(),
		"episodes":               snapshot.EpisodeCount(),
		"data_loaded_at":         snapshot.LoadedAt.UTC().Format(time.RFC3339),
		"checked_at":             time.Now().UTC().Format(time.RFC3339),
	}
}

// VersionInfo 版本信息体。
func (r *Recommender) VersionInfo() map[string]any {
	body := r.registry.VersionInfo()
	body["service"] = "rec-server-go"
	body["config_version"] = r.experiments.Version()
	body["data_dir"] = r.cfg.DataDir
	body["artifacts_dir"] = r.cfg.ArtifactsDir
	body["experiment_config"] = r.cfg.ExperimentConfig
	rankReady, rankFallback, rankSource, rankVersion, rankFeatureVersion, rankDetail := r.rank.ModelStatus()
	body["rank_model_version"] = rankVersion
	body["rank_model_source"] = rankSource
	body["rank_model_fallback"] = rankFallback || !rankReady
	body["rank_model_feature_version"] = rankFeatureVersion
	body["rank_model_detail"] = rankDetail
	fusionReady, fusionFallback, fusionSource, fusionVersion, fusionLabel, fusionDetail := r.rank.FusionStatus()
	body["decision_model_version"] = fusionVersion
	body["decision_model_source"] = fusionSource
	body["decision_model_fallback"] = fusionFallback || !fusionReady
	body["decision_model_ready"] = fusionReady
	body["decision_model_train_label"] = fusionLabel
	body["decision_model_detail"] = fusionDetail
	fsReady, fsFallback, fsSource, fsVersion, fsAsOf, fsDetail := r.artFeature.Status()
	body["feature_store_version"] = fsVersion
	body["feature_store_source"] = fsSource
	body["feature_store_fallback"] = fsFallback || !fsReady
	body["feature_store_as_of"] = fsAsOf
	body["feature_store_detail"] = fsDetail
	_, _, indexType, indexVersion, indexDetail, _ := r.holder.Status()
	body["index_type"] = indexType
	body["vector_index_version"] = indexVersion
	body["vector_index_detail"] = indexDetail
	genReady, genSource, genVersion, genDetail, genCount := r.generative.Status()
	body["generative_source"] = genSource
	body["generative_version"] = genVersion
	body["generative_ready"] = genReady
	body["generative_drama_count"] = genCount
	body["generative_detail"] = genDetail
	return body
}

// ReloadInfo admin/reload 返回体。
func (r *Recommender) ReloadInfo() map[string]any {
	rankReady, rankFallback, rankSource, _, _, _ := r.rank.ModelStatus()
	fusionReady, fusionFallback, fusionSource, _, _, _ := r.rank.FusionStatus()
	fsReady, fsFallback, fsSource, _, _, _ := r.artFeature.Status()
	_, _, indexType, _, _, _ := r.holder.Status()
	genReady, genSource, _, _, _ := r.generative.Status()
	return map[string]any{
		"status":                  "reloaded",
		"model_version":           r.registry.Version(),
		"index_version":           r.registry.IndexVersion(),
		"rank_model_source":       rankSource,
		"rank_model_fallback":     rankFallback || !rankReady,
		"decision_model_source":   fusionSource,
		"decision_model_fallback": fusionFallback || !fusionReady,
		"decision_model_ready":    fusionReady,
		"feature_store_source":    fsSource,
		"feature_store_fallback":  fsFallback || !fsReady,
		"index_type":              indexType,
		"stable_version":          r.registry.Version(),
		"canary_version":          nullable(r.registry.CanaryVersion()),
		"canary_traffic":          r.registry.CanaryTraffic(),
		"generative_source":       genSource,
		"generative_ready":        genReady,
		"checked_at":              time.Now().UTC().Format(time.RFC3339),
	}
}

// BadRequest 参数错误。
type BadRequest struct{ Message string }

func (e *BadRequest) Error() string { return e.Message }

func (r *Recommender) clampLimit(requested *int) int {
	value := r.cfg.DefaultPageSize
	if requested != nil {
		value = *requested
	}
	if value < 1 {
		return 1
	}
	if value > 50 {
		return 50
	}
	return value
}

func newTraceID() string {
	buffer := make([]byte, 16)
	if _, err := rand.Read(buffer); err != nil {
		return hex.EncodeToString([]byte(time.Now().UTC().Format("20060102150405.000000")))
	}
	return hex.EncodeToString(buffer)
}

func nullable(value string) any {
	if strings.TrimSpace(value) == "" {
		return nil
	}
	return value
}
