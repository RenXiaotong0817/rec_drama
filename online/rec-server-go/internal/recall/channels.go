// 模块：召回通道
// 作用：与 Java recall/*.java 对齐：popular/genre/i2i/exploration/vector/generative。
package recall

import (
	"sort"
	"time"

	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/model"
)

// GenreSpace 题材向量空间（本地兜底）。
var genreSpace = []string{"都市", "古装", "悬疑", "甜宠", "逆袭", "年代", "脑洞", "家庭"}

// channel 是召回通道接口。
type channel interface {
	Name() string
	Recall(user model.UserProfile, snapshot model.FeatureSnapshot, limit int, requestChannel string, version string) []model.ScoredDrama
}

type popular struct{}

func (popular) Name() string { return "popular" }

func (popular) Recall(_ model.UserProfile, snapshot model.FeatureSnapshot, limit int, _ string, _ string) []model.ScoredDrama {
	out := make([]model.ScoredDrama, 0, len(snapshot.Dramas))
	for _, drama := range snapshot.Dramas {
		out = append(out, model.ScoredDrama{DramaID: drama.ID, Score: drama.HeatPrior, Channel: "popular"})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Score == out[j].Score {
			return out[i].DramaID < out[j].DramaID
		}
		return out[i].Score > out[j].Score
	})
	if len(out) > limit {
		out = out[:limit]
	}
	return out
}

type genre struct{}

func (genre) Name() string { return "genre" }

func (genre) Recall(user model.UserProfile, snapshot model.FeatureSnapshot, limit int, _ string, _ string) []model.ScoredDrama {
	out := make([]model.ScoredDrama, 0, len(snapshot.Dramas))
	for _, drama := range snapshot.Dramas {
		score := 0.70*snapshot.GenreAffinity(user.ID, drama.Genre) + 0.30*drama.HeatPrior
		if score <= 0 {
			continue
		}
		out = append(out, model.ScoredDrama{DramaID: drama.ID, Score: score, Channel: "genre"})
	}
	return topN(out, limit)
}

type i2i struct{}

func (i2i) Name() string { return "i2i" }

func (i2i) Recall(user model.UserProfile, snapshot model.FeatureSnapshot, limit int, _ string, _ string) []model.ScoredDrama {
	seeds := map[string]bool{}
	for _, id := range user.LongTermDramaIDs {
		seeds[id] = true
	}
	for _, id := range user.SessionDramaIDs {
		seeds[id] = true
	}
	if len(seeds) == 0 {
		return nil
	}
	seedGenres := map[string]bool{}
	for id := range seeds {
		if drama, ok := snapshot.DramaByID(id); ok {
			seedGenres[drama.Genre] = true
		}
	}
	out := []model.ScoredDrama{}
	for _, drama := range snapshot.Dramas {
		if seeds[drama.ID] || !seedGenres[drama.Genre] {
			continue
		}
		score := 0.50 + 0.30*drama.HeatPrior + 0.20*snapshot.GenreAffinity(user.ID, drama.Genre)
		out = append(out, model.ScoredDrama{DramaID: drama.ID, Score: score, Channel: "i2i"})
	}
	return topN(out, limit)
}

type exploration struct{}

func (exploration) Name() string { return "exploration" }

func (exploration) Recall(user model.UserProfile, snapshot model.FeatureSnapshot, limit int, _ string, _ string) []model.ScoredDrama {
	out := []model.ScoredDrama{}
	for _, drama := range snapshot.Dramas {
		if !drama.IsNew {
			continue
		}
		score := 0.45 + 0.25*(1.0-drama.HeatPrior) + 0.30*snapshot.GenreAffinity(user.ID, drama.Genre)
		out = append(out, model.ScoredDrama{DramaID: drama.ID, Score: score, Channel: "exploration"})
	}
	return topN(out, limit)
}

type vectorChannel struct {
	holder *IndexHolder
}

func (vectorChannel) Name() string { return "vector" }

func (c vectorChannel) Recall(user model.UserProfile, snapshot model.FeatureSnapshot, limit int, _ string, version string) []model.ScoredDrama {
	ready, _, _, _, _, dimension := c.holder.Status()
	if !ready {
		return genreFallback(user, snapshot, limit)
	}
	query, ok := c.holder.UserVector(user.ID, version)
	if !ok {
		query, ok = c.holder.MeanItemVectors(historyIDs(user), version)
	}
	if !ok {
		if dimension == len(genreSpace)+1 {
			return genreFallback(user, snapshot, limit)
		}
		return nil
	}
	hits := c.holder.Search(query, limit, version, "vector")
	if len(hits) > 0 {
		return hits
	}
	if dimension == len(genreSpace)+1 {
		return genreFallback(user, snapshot, limit)
	}
	return nil
}

type generativeChannel struct {
	client *GenerativeClient
}

func (generativeChannel) Name() string { return "generative" }

func (c generativeChannel) Recall(user model.UserProfile, snapshot model.FeatureSnapshot, limit int, _ string, version string) []model.ScoredDrama {
	return c.client.Recall(user, snapshot, limit, version)
}

func genreFallback(user model.UserProfile, snapshot model.FeatureSnapshot, limit int) []model.ScoredDrama {
	userVec := make([]float64, len(genreSpace)+1)
	nonzero := false
	for i, name := range genreSpace {
		userVec[i] = snapshot.GenreAffinity(user.ID, name)
		nonzero = nonzero || userVec[i] > 0
	}
	userVec[len(genreSpace)] = 0.40 * user.FollowRate
	nonzero = nonzero || userVec[len(genreSpace)] > 0
	if !nonzero {
		return nil
	}
	out := []model.ScoredDrama{}
	for _, drama := range snapshot.Dramas {
		itemVec := make([]float64, len(genreSpace)+1)
		for i, name := range genreSpace {
			if name == drama.Genre {
				itemVec[i] = 1.0
			}
		}
		itemVec[len(genreSpace)] = 0.40 * drama.HeatPrior
		score := cosine(userVec, itemVec)
		if score <= 0 {
			continue
		}
		out = append(out, model.ScoredDrama{DramaID: drama.ID, Score: score, Channel: "vector"})
	}
	return topN(out, limit)
}

func cosine(a, b []float64) float64 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	dotSum, normA, normB := 0.0, 0.0, 0.0
	for i := 0; i < n; i++ {
		dotSum += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	return dotSum / (sqrt(normA) * sqrt(normB))
}

func historyIDs(user model.UserProfile) []string {
	ids := []string{}
	ids = append(ids, user.SessionDramaIDs...)
	ids = append(ids, user.LongTermDramaIDs...)
	return ids
}

func topN(items []model.ScoredDrama, limit int) []model.ScoredDrama {
	sort.Slice(items, func(i, j int) bool {
		if items[i].Score == items[j].Score {
			return items[i].DramaID < items[j].DramaID
		}
		return items[i].Score > items[j].Score
	})
	if len(items) > limit {
		items = items[:limit]
	}
	return items
}

// ChannelResult 是单路召回结果。
type ChannelResult struct {
	Channel   string
	Items     []model.ScoredDrama
	LatencyMs int64
}

// Result 是多路召回汇总。
type Result struct {
	Channels       []ChannelResult
	DegradeReasons []string
}

// Sizes 各通道条数。
func (r Result) Sizes() map[string]int {
	out := map[string]int{}
	for _, channel := range r.Channels {
		out[channel.Channel] = len(channel.Items)
	}
	return out
}

// MaxLatencyMs 最大单路耗时。
func (r Result) MaxLatencyMs() int64 {
	var max int64
	for _, channel := range r.Channels {
		if channel.LatencyMs > max {
			max = channel.LatencyMs
		}
	}
	return max
}

// Orchestrator 并行跑多路召回。
type Orchestrator struct {
	channels      []channel
	defaultQuota  int
	recallTimeout time.Duration
}

// NewOrchestrator 创建编排器。
// 通道顺序对齐 Java Spring 按 bean 名注入的 List<RecallChannel>：
// ExplorationRecall / GenerativeRecallChannel / GenreAffinityRecall / I2iRecall / PopularRecall / VectorRecall。
func NewOrchestrator(holder *IndexHolder, generative *GenerativeClient, defaultQuota, recallTimeoutMs int) *Orchestrator {
	return &Orchestrator{
		channels: []channel{
			exploration{},
			generativeChannel{client: generative},
			genre{},
			i2i{},
			popular{},
			vectorChannel{holder: holder},
		},
		defaultQuota:  defaultQuota,
		recallTimeout: time.Duration(recallTimeoutMs) * time.Millisecond,
	}
}

// Recall 并发召回并按配额截断。
func (o *Orchestrator) Recall(user model.UserProfile, snapshot model.FeatureSnapshot, quotas map[string]int, requestChannel, version string) Result {
	type outcome struct {
		name    string
		items   []model.ScoredDrama
		latency int64
		err     error
	}
	type job struct {
		ch    channel
		quota int
	}
	jobs := make([]job, 0, len(o.channels))
	for _, ch := range o.channels {
		quota := quotas[ch.Name()]
		if quota == 0 {
			quota = o.defaultQuota
		}
		if quota <= 0 {
			continue
		}
		jobs = append(jobs, job{ch: ch, quota: quota})
	}
	// 按注册顺序收集，保证 recall_tags 插入顺序与 Java futures.get(i) 一致。
	results := make([]outcome, len(jobs))
	done := make(chan struct{})
	for index, item := range jobs {
		go func(index int, item job) {
			start := time.Now()
			finished := make(chan []model.ScoredDrama, 1)
			go func() { finished <- item.ch.Recall(user, snapshot, item.quota, requestChannel, version) }()
			select {
			case items := <-finished:
				results[index] = outcome{name: item.ch.Name(), items: items, latency: time.Since(start).Milliseconds()}
			case <-time.After(o.recallTimeout):
				results[index] = outcome{name: item.ch.Name(), latency: time.Since(start).Milliseconds(), err: errTimeout{item.ch.Name()}}
			}
			done <- struct{}{}
		}(index, item)
	}
	for range jobs {
		<-done
	}
	collected := Result{Channels: []ChannelResult{}, DegradeReasons: []string{}}
	for _, out := range results {
		if out.err != nil {
			collected.DegradeReasons = append(collected.DegradeReasons, "recall_timeout:"+out.name)
			continue
		}
		collected.Channels = append(collected.Channels, ChannelResult{Channel: out.name, Items: out.items, LatencyMs: out.latency})
	}
	return collected
}

type errTimeout struct{ name string }

func (e errTimeout) Error() string { return "recall timeout: " + e.name }

// PopularFallback 保底单路召回。
func (o *Orchestrator) PopularFallback(user model.UserProfile, snapshot model.FeatureSnapshot, limit int, requestChannel string) Result {
	start := time.Now()
	items := popular{}.Recall(user, snapshot, limit, requestChannel, "")
	return Result{
		Channels:       []ChannelResult{{Channel: "popular_fallback", Items: items, LatencyMs: time.Since(start).Milliseconds()}},
		DegradeReasons: []string{"fallback_popular"},
	}
}
