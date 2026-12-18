// Package rerank 实现重排业务约束（题材上限、新剧配额、同剧只出一条）。
//
// 模块：重排
// 作用：与 Java RerankService 对齐。
package rerank

import "github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/model"

// Service 重排服务。
type Service struct {
	maxPerGenre int
	maxNewSlots int
}

// New 创建重排。
func New(maxPerGenre, maxNewSlots int) *Service {
	if maxPerGenre <= 0 {
		maxPerGenre = 3
	}
	if maxNewSlots < 0 {
		maxNewSlots = 0
	}
	return &Service{maxPerGenre: maxPerGenre, maxNewSlots: maxNewSlots}
}

// Rerank 两轮挑选：第一轮守约束，第二轮补齐。
func (s *Service) Rerank(ranked []*model.Candidate, limit int) []*model.Candidate {
	selected := make([]*model.Candidate, 0, limit)
	selectedDramas := map[string]bool{}
	genreCounts := map[string]int{}
	newCount := 0
	for pass := 0; pass < 2 && len(selected) < limit; pass++ {
		for _, candidate := range ranked {
			if len(selected) >= limit {
				break
			}
			dramaID := candidate.Drama.ID
			if selectedDramas[dramaID] {
				continue
			}
			selectedDramas[dramaID] = true
			genre := candidate.Drama.Genre
			genreBlocked := pass == 0 && genreCounts[genre] >= s.maxPerGenre
			newBlocked := pass == 0 && candidate.Drama.IsNew && newCount >= s.maxNewSlots
			if genreBlocked || newBlocked {
				delete(selectedDramas, dramaID)
				continue
			}
			selected = append(selected, candidate)
			genreCounts[genre]++
			if candidate.Drama.IsNew {
				newCount++
			}
		}
	}
	return selected
}
