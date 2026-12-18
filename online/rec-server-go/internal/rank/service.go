// 模块：精排服务
// 作用：与 Java RankService 对齐：模型优先，缺失回退 P0 规则；输出融合分。
package rank

import (
	"math"
	"sort"

	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/artifact"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/model"
)

var defaultWeights = map[string]float64{"click": 0.25, "valid_play": 0.30, "finish": 0.25, "next_ep": 0.20}

// Service 精排服务。
type Service struct {
	limit    int
	model    *OnlineModel
	fusion   *DecisionFusion
	registry *artifact.Registry
}

// NewService 创建精排服务。
func NewService(limit int, model *OnlineModel, fusion *DecisionFusion, registry *artifact.Registry) *Service {
	return &Service{limit: limit, model: model, fusion: fusion, registry: registry}
}

// Rank 打分并排序截断。
func (s *Service) Rank(candidates []*model.Candidate, user model.UserProfile, snapshot model.FeatureSnapshot, weights map[string]float64, channel string, useDecision bool) []*model.Candidate {
	if len(weights) == 0 {
		weights = defaultWeights
	}
	assignment := s.registry.Assign(user.ID)
	if !s.applyModel(candidates, user, snapshot, weights, channel, useDecision, assignment.Version) {
		s.applyRules(candidates, user, snapshot, weights, useDecision, assignment.Version)
	}
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].FinalScore == candidates[j].FinalScore {
			return candidates[i].Drama.ID < candidates[j].Drama.ID
		}
		return candidates[i].FinalScore > candidates[j].FinalScore
	})
	if s.limit > 0 && len(candidates) > s.limit {
		candidates = candidates[:s.limit]
	}
	return candidates
}

// ReloadModel 重载精排模型。
func (s *Service) ReloadModel() { s.model.Reload() }

// ReloadFusion 重载决策融合模型。
func (s *Service) ReloadFusion() { s.fusion.Reload() }

// ModelStatus 精排模型状态。
func (s *Service) ModelStatus() (ready, fallback bool, source, version, featureVersion, detail string) {
	return s.model.Status()
}

// FusionStatus 决策融合状态。
func (s *Service) FusionStatus() (ready, fallback bool, source, version, trainLabel, detail string) {
	return s.fusion.Status()
}

// ModelFallback 模型是否降级。
func (s *Service) ModelFallback() bool {
	ready, fallback, _, _, _, _ := s.model.Status()
	return !ready && fallback
}

// DecisionFallback 决策模型是否降级。
func (s *Service) DecisionFallback() bool {
	ready, fallback, _, _, _, _ := s.fusion.Status()
	return !ready && fallback
}

func (s *Service) applyModel(candidates []*model.Candidate, user model.UserProfile, snapshot model.FeatureSnapshot, weights map[string]float64, channel string, useDecision bool, version string) bool {
	ready, _, _, _, _, _ := s.model.Status()
	if !ready {
		return false
	}
	for pos, candidate := range candidates {
		scores, err := s.model.Predict(user, candidate, snapshot, channel, version, pos+1)
		if err != nil {
			return false
		}
		fused := s.fuse(user.ID, scores, weights, useDecision, version)
		candidate.RankScores = map[string]float64{}
		for task, score := range scores {
			candidate.RankScores[task] = round(score)
		}
		candidate.FinalScore = round(fused + stableNoise(user.ID, candidate.Drama.ID))
	}
	return true
}

func (s *Service) applyRules(candidates []*model.Candidate, user model.UserProfile, snapshot model.FeatureSnapshot, weights map[string]float64, useDecision bool, version string) {
	for _, candidate := range candidates {
		affinity := candidate.GenreAffinity
		heat := candidate.Drama.HeatPrior
		recallScore := clamp01(candidate.RecallScore)
		newness := 0.0
		if candidate.Drama.IsNew {
			newness = 1.0
		}
		sweet := durationSweet(candidate)
		continuation := 0.3
		if snapshot.Progress(user.ID, candidate.Drama.ID) > 0 {
			continuation = 1.0
		}
		scores := map[string]float64{
			"click":      sigmoid(1.60*affinity + 0.80*heat + 0.50*recallScore + 0.20*newness - 0.60),
			"valid_play": sigmoid(1.30*affinity + 0.70*heat + 0.40*recallScore + 0.30*newness - 0.40),
			"finish":     sigmoid(1.10*affinity + 0.50*heat + 0.30*sweet + 0.20*continuation - 0.25),
			"next_ep":    sigmoid(1.40*affinity + 0.60*heat + 0.50*continuation + 0.20*recallScore - 0.70),
		}
		fused := s.fuse(user.ID, scores, weights, useDecision, version)
		candidate.RankScores = map[string]float64{}
		for task, score := range scores {
			candidate.RankScores[task] = round(score)
		}
		candidate.FinalScore = round(fused + stableNoise(user.ID, candidate.Drama.ID))
	}
}

func (s *Service) fuse(userID string, scores, weights map[string]float64, useDecision bool, version string) float64 {
	if useDecision {
		if ready, _, _, _, _, _ := s.fusion.Status(); ready {
			if fused, err := s.fusion.Fuse(scores, version); err == nil {
				return fused
			}
		}
	}
	total := 0.0
	for task := range defaultWeights {
		total += weightOf(weights, task) * scores[task]
	}
	return total
}

func weightOf(weights map[string]float64, task string) float64 {
	if value, ok := weights[task]; ok {
		return value
	}
	return defaultWeights[task]
}

func durationSweet(candidate *model.Candidate) float64 {
	const midpoint = 120_000.0
	distance := math.Abs(float64(candidate.Episode.DurationMs) - midpoint)
	return clamp01(1.0 - distance/midpoint)
}

func stableNoise(userID, dramaID string) float64 {
	hash := artifact.JavaFloorMod(artifact.JavaHash(userID+"|"+dramaID), 1000)
	return float64(hash) / 100_000.0
}

func clamp01(value float64) float64 {
	if value < 0 {
		return 0
	}
	if value > 1 {
		return 1
	}
	return value
}

func round(value float64) float64 {
	return math.Round(value*10000) / 10000
}
