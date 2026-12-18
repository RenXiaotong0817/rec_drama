// Package rank 实现在线精排（hashed 多任务线性）与决策融合。
//
// 模块：在线精排
// 作用：与 Java OnlineRankModel 对齐：FNV-1a 特征哈希 → 多任务 sigmoid。
package rank

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/artifact"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/feature"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/model"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/recall"
)

var defaultTasks = []string{"click", "valid_play", "finish", "next_ep"}

type modelSlot struct {
	modelVersion   string
	featureVersion string
	dimension      int
	tasks          []string
	weights        map[string]map[int]float64
	stats          map[string]feature.DramaStat
	users          map[string]int
}

// OnlineModel 加载并推理 rank_model.json。
type OnlineModel struct {
	root     string
	registry *artifact.Registry
	store    *feature.ArtifactStore

	ready          bool
	fallback       bool
	detail         string
	source         string
	modelVersion   string
	featureVersion string
	dimension      int
	activeVersion  string
	slots          map[string]*modelSlot
}

// NewOnlineModel 创建精排模型。
func NewOnlineModel(root string, registry *artifact.Registry, store *feature.ArtifactStore) *OnlineModel {
	return &OnlineModel{root: root, registry: registry, store: store, source: "p0_rules", modelVersion: "p0-rules", featureVersion: "none", slots: map[string]*modelSlot{}}
}

// Reload 重新加载。
func (m *OnlineModel) Reload() {
	stable := m.registry.Version()
	loaded := map[string]*modelSlot{}
	stableSlot, err := m.loadSlot(stable)
	if err != nil || stableSlot == nil {
		m.ready, m.fallback, m.source, m.detail = false, err != nil, "p0_rules", "rank_model.json unavailable for "+stable
		m.slots = map[string]*modelSlot{}
		return
	}
	loaded[stable] = stableSlot
	if canary := m.registry.CanaryVersion(); canary != "" && canary != stable {
		if canarySlot, err := m.loadSlot(canary); err == nil && canarySlot != nil {
			loaded[canary] = canarySlot
		}
	}
	m.ready, m.fallback, m.source = true, false, "hashed_linear_model"
	m.activeVersion, m.slots = stable, loaded
	m.modelVersion, m.featureVersion, m.dimension = stableSlot.modelVersion, stableSlot.featureVersion, stableSlot.dimension
	m.detail = "loaded rank_model versions=" + strings.Join(modelSlotKeys(loaded), ",")
}

// Status 状态。
func (m *OnlineModel) Status() (ready, fallback bool, source, modelVersion, featureVersion, detail string) {
	return m.ready, m.fallback, m.source, m.modelVersion, m.featureVersion, m.detail
}

// Predict 多任务打分。
func (m *OnlineModel) Predict(user model.UserProfile, candidate *model.Candidate, snapshot model.FeatureSnapshot, channel, version string, pos int) (map[string]float64, error) {
	slot := m.slotFor(version)
	if slot == nil {
		return nil, fmt.Errorf("rank model slot missing for %s", version)
	}
	names := m.featureNames(user, candidate, snapshot, channel, version, slot, pos)
	scores := make([]float64, len(slot.tasks))
	for _, name := range names {
		index := int(recall.FNV1a(name) % uint64(slot.dimension))
		for t, task := range slot.tasks {
			if weights, ok := slot.weights[task]; ok {
				scores[t] += weights[index]
			}
		}
	}
	out := make(map[string]float64, len(slot.tasks))
	for t, task := range slot.tasks {
		out[task] = sigmoid(scores[t])
	}
	return out, nil
}

func (m *OnlineModel) slotFor(version string) *modelSlot {
	if slot, ok := m.slots[version]; ok {
		return slot
	}
	return m.slots[m.activeVersion]
}

func (m *OnlineModel) loadSlot(version string) (*modelSlot, error) {
	if strings.TrimSpace(version) == "" || version == "mock-0.1.0" {
		return nil, nil
	}
	raw, err := os.ReadFile(filepath.Join(m.root, version, "rank_model.json"))
	if err != nil {
		return nil, nil
	}
	parsed := struct {
		ModelVersion   string                        `json:"model_version"`
		FeatureVersion string                        `json:"feature_version"`
		Dimension      int                           `json:"dimension"`
		Tasks          []string                      `json:"tasks"`
		Weights        map[string]map[string]float64 `json:"weights"`
		Stats          struct {
			Drama map[string]feature.DramaStat `json:"drama"`
			User  map[string]struct {
				RecentFinishCnt int `json:"recent_finish_cnt"`
			} `json:"user"`
		} `json:"stats"`
	}{}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return nil, err
	}
	if parsed.Dimension <= 0 {
		return nil, fmt.Errorf("rank model dimension must be positive")
	}
	tasks := parsed.Tasks
	if len(tasks) == 0 {
		tasks = defaultTasks
	}
	weights := map[string]map[int]float64{}
	for _, task := range tasks {
		converted := map[int]float64{}
		for key, value := range parsed.Weights[task] {
			var index int
			if _, err := fmt.Sscanf(key, "%d", &index); err != nil {
				continue
			}
			if value != 0 {
				converted[index] = value
			}
		}
		weights[task] = converted
	}
	users := map[string]int{}
	for id, stat := range parsed.Stats.User {
		users[id] = stat.RecentFinishCnt
	}
	dramaStats := map[string]feature.DramaStat{}
	for id, stat := range parsed.Stats.Drama {
		dramaStats[id] = stat
	}
	return &modelSlot{
		modelVersion: parsed.ModelVersion, featureVersion: parsed.FeatureVersion,
		dimension: parsed.Dimension, tasks: tasks, weights: weights, stats: dramaStats, users: users,
	}, nil
}

func (m *OnlineModel) featureNames(user model.UserProfile, candidate *model.Candidate, snapshot model.FeatureSnapshot, channel, version string, slot *modelSlot, pos int) []string {
	drama := candidate.Drama
	features := make([]string, 0, 24)
	features = append(features,
		"bias", "channel="+channel, "pos="+bucketInt(float64(pos)),
		"duration="+durationBucket(candidate.Episode.DurationMs),
		"same_next=0", "cold=0", "progress=0")
	for i := 0; i < minInt(3, len(user.DeclaredGenres)); i++ {
		features = append(features, "u_genre="+user.DeclaredGenres[i])
	}
	for i := 0; i < minInt(2, len(user.NewsInterestTags)); i++ {
		features = append(features, "u_tag="+user.NewsInterestTags[i])
	}
	features = append(features,
		"u_active7="+bucketInt(float64(user.ActiveDays7)),
		"u_follow="+bucketInt(user.FollowRate*100.0))
	recentFinish, ok := m.store.RecentFinishFor(user.ID, version)
	if !ok {
		recentFinish = slot.users[user.ID]
	}
	features = append(features, "u_recent_finish="+bucketInt(float64(recentFinish)))
	features = append(features,
		"d_genre="+drama.Genre, "d_status="+drama.SeriesStatus,
		"d_new="+boolString(drama.IsNew), "d_heat="+bucketInt(drama.HeatPrior*100.0))
	stat, ok := m.store.DramaStatFor(drama.ID, version)
	if !ok {
		stat = slot.stats[drama.ID]
	}
	features = append(features,
		"d_ctr="+bucketFloat(stat.Ctr*100.0),
		"d_finish="+bucketFloat(stat.FinishRate*100.0),
		"d_online="+bucketInt(float64(stat.OnlineDays)))
	features = append(features,
		"s_session="+bucketInt(float64(len(user.SessionDramaIDs))),
		"s_long="+bucketInt(float64(len(user.LongTermDramaIDs))),
		"s_progress="+bucketInt(float64(snapshot.ProgressSize(user.ID))))
	if n := len(user.SessionDramaIDs); n > 0 {
		features = append(features, "s_last="+user.SessionDramaIDs[n-1])
	}
	return features
}

func durationBucket(durationMs int64) string {
	switch {
	case durationMs < 70_000:
		return "1"
	case durationMs < 110_000:
		return "2"
	case durationMs < 150_000:
		return "3"
	default:
		return "4"
	}
}

func bucketFloat(value float64) string { return bucketInt(value) }

func bucketInt(value float64) string {
	if value <= 0 {
		return "0"
	}
	bucket := int(math.Log1p(value))
	if bucket > 10 {
		bucket = 10
	}
	return fmt.Sprintf("%d", bucket)
}

func sigmoid(value float64) float64 { return 1.0 / (1.0 + math.Exp(-value)) }

func boolString(value bool) string {
	if value {
		return "1"
	}
	return "0"
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func modelSlotKeys(m map[string]*modelSlot) []string {
	out := make([]string, 0, len(m))
	for key := range m {
		out = append(out, key)
	}
	for i := 1; i < len(out); i++ {
		for j := i; j > 0 && out[j] < out[j-1]; j-- {
			out[j], out[j-1] = out[j-1], out[j]
		}
	}
	return out
}
