// Package model 定义在线链路共用的实体与请求上下文。
//
// 模块：领域模型
// 作用：与 Java 版 model/*.java 对齐：剧、集、用户画像、特征快照、候选。
package model

import (
	"sort"
	"time"
)

// Drama 是剧级元数据。
type Drama struct {
	ID           string
	Title        string
	Genre        string
	SeriesStatus string
	OnlineTime   time.Time
	HeatPrior    float64
	EpisodeCount int
	IsNew        bool
}

// Episode 是集级元数据。
type Episode struct {
	ID         string
	DramaID    string
	EpNo       int
	DurationMs int64
	Title      string
}

// UserProfile 是在线用的用户画像。
type UserProfile struct {
	ID               string
	Gender           string
	AgeBucket        string
	CityLevel        string
	DeclaredGenres   []string
	NewsInterestTags []string
	ActiveDays1      int
	ActiveDays7      int
	ActiveDays30     int
	FollowRate       float64
	LongTermDramaIDs []string
	SessionDramaIDs  []string
}

// AnonymousUser 返回冷启用户。
func AnonymousUser(userID string) UserProfile {
	return UserProfile{
		ID: userID, Gender: "U", AgeBucket: "unknown", CityLevel: "unknown",
		DeclaredGenres: []string{}, NewsInterestTags: []string{},
		LongTermDramaIDs: []string{}, SessionDramaIDs: []string{},
	}
}

// Cold 表示活跃度低的冷启用户。
func (u UserProfile) Cold() bool { return u.ActiveDays30 <= 2 }

// FeatureSnapshot 是一次请求可见的特征视图。
type FeatureSnapshot struct {
	Users               map[string]UserProfile
	Dramas              map[string]Drama
	EpisodesByDrama     map[string][]Episode
	ProgressByUser      map[string]map[string]int
	GenreAffinityByUser map[string]map[string]float64
	LoadedAt            time.Time
}

// EmptySnapshot 返回空快照。
func EmptySnapshot() FeatureSnapshot {
	return FeatureSnapshot{
		Users: map[string]UserProfile{}, Dramas: map[string]Drama{},
		EpisodesByDrama: map[string][]Episode{}, ProgressByUser: map[string]map[string]int{},
		GenreAffinityByUser: map[string]map[string]float64{}, LoadedAt: time.Unix(0, 0),
	}
}

// UserOrAnonymous 取用户画像，缺失时给匿名画像。
func (s FeatureSnapshot) UserOrAnonymous(userID string) UserProfile {
	if user, ok := s.Users[userID]; ok {
		return user
	}
	return AnonymousUser(userID)
}

// HasUser 判断画像是否存在。
func (s FeatureSnapshot) HasUser(userID string) bool { _, ok := s.Users[userID]; return ok }

// DramaByID 取剧。
func (s FeatureSnapshot) DramaByID(dramaID string) (Drama, bool) {
	drama, ok := s.Dramas[dramaID]
	return drama, ok
}

// EpisodesOf 取某剧的集列表（按 EpNo 升序）。
func (s FeatureSnapshot) EpisodesOf(dramaID string) []Episode { return s.EpisodesByDrama[dramaID] }

// Progress 取用户在某剧的进度。
func (s FeatureSnapshot) Progress(userID, dramaID string) int {
	return s.ProgressByUser[userID][dramaID]
}

// NextEpisode 取下一集。
func (s FeatureSnapshot) NextEpisode(userID, dramaID string) (Episode, bool) {
	episodes := s.EpisodesOf(dramaID)
	if len(episodes) == 0 {
		return Episode{}, false
	}
	next := s.Progress(userID, dramaID) + 1
	if next > len(episodes) {
		return Episode{}, false
	}
	return episodes[next-1], true
}

// GenreAffinity 取题材亲和度。
func (s FeatureSnapshot) GenreAffinity(userID, genre string) float64 {
	return s.GenreAffinityByUser[userID][genre]
}

// ProgressSize 取用户进度记录数。
func (s FeatureSnapshot) ProgressSize(userID string) int { return len(s.ProgressByUser[userID]) }

// UserCount 用户数。
func (s FeatureSnapshot) UserCount() int { return len(s.Users) }

// DramaCount 剧数。
func (s FeatureSnapshot) DramaCount() int { return len(s.Dramas) }

// EpisodeCount 集数。
func (s FeatureSnapshot) EpisodeCount() int {
	total := 0
	for _, episodes := range s.EpisodesByDrama {
		total += len(episodes)
	}
	return total
}

// ScoredDrama 是召回通道输出。
type ScoredDrama struct {
	DramaID string
	Score   float64
	Channel string
}

// Candidate 贯穿粗排/精排/重排。
type Candidate struct {
	Drama         Drama
	Episode       Episode
	RecallScore   float64
	GenreAffinity float64
	PrerankScore  float64
	FinalScore    float64
	RecallTags    []string
	RankScores    map[string]float64
}

// NewCandidate 构造候选。
func NewCandidate(drama Drama, episode Episode, recallScore, affinity float64) *Candidate {
	return &Candidate{
		Drama: drama, Episode: episode, RecallScore: recallScore,
		GenreAffinity: affinity, RecallTags: []string{}, RankScores: map[string]float64{},
	}
}

// SortEpisodes 按集号排序。
func SortEpisodes(episodes []Episode) {
	sort.Slice(episodes, func(i, j int) bool { return episodes[i].EpNo < episodes[j].EpNo })
}
