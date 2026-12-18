// Package prerank 实现粗排：多路合并去重、挂下一集、轻量打分与截断。
//
// 模块：粗排
// 作用：与 Java PrerankService 对齐。
package prerank

import (
	"sort"

	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/model"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/recall"
)

// Service 粗排服务。
type Service struct {
	limit     int
	blacklist map[string]bool
}

// New 创建粗排。
func New(limit int, blacklist []string) *Service {
	set := map[string]bool{}
	for _, id := range blacklist {
		set[id] = true
	}
	return &Service{limit: limit, blacklist: set}
}

type merged struct {
	score float64
	tags  []string
}

// Build 合并通道并打分。
func (s *Service) Build(channels []recall.ChannelResult, user model.UserProfile, snapshot model.FeatureSnapshot) []*model.Candidate {
	mergedByDrama := map[string]*merged{}
	order := []string{}
	for _, channel := range channels {
		for _, scored := range channel.Items {
			entry, ok := mergedByDrama[scored.DramaID]
			if !ok {
				entry = &merged{}
				mergedByDrama[scored.DramaID] = entry
				order = append(order, scored.DramaID)
			}
			if scored.Score > entry.score {
				entry.score = scored.Score
			}
			if !contains(entry.tags, channel.Channel) {
				entry.tags = append(entry.tags, channel.Channel)
			}
		}
	}

	candidates := make([]*model.Candidate, 0, len(order))
	for _, dramaID := range order {
		if s.blacklist[dramaID] {
			continue
		}
		drama, ok := snapshot.DramaByID(dramaID)
		if !ok {
			continue
		}
		episode, ok := snapshot.NextEpisode(user.ID, dramaID)
		if !ok {
			continue
		}
		entry := mergedByDrama[dramaID]
		affinity := snapshot.GenreAffinity(user.ID, drama.Genre)
		candidate := model.NewCandidate(drama, episode, entry.score, affinity)
		candidate.RecallTags = append(candidate.RecallTags, entry.tags...)
		candidate.PrerankScore = 0.55*clamp(entry.score) + 0.25*drama.HeatPrior + 0.20*affinity
		candidates = append(candidates, candidate)
	}

	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].PrerankScore == candidates[j].PrerankScore {
			return candidates[i].Drama.ID < candidates[j].Drama.ID
		}
		return candidates[i].PrerankScore > candidates[j].PrerankScore
	})
	if s.limit > 0 && len(candidates) > s.limit {
		candidates = candidates[:s.limit]
	}
	return candidates
}

func clamp(value float64) float64 {
	if value < 0 {
		return 0
	}
	if value > 1 {
		return 1
	}
	return value
}

func contains(list []string, value string) bool {
	for _, item := range list {
		if item == value {
			return true
		}
	}
	return false
}
