// Package feature 提供特征仓：本地 CSV 快照 + artifact feature_store。
//
// 模块：在线特征
// 作用：与 Java LocalCsvFeatureStore / ArtifactFeatureStore / FeatureCache 对齐。
package feature

import (
	"container/list"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/artifact"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/model"
)

// Cache 是小容量 LRU。
type Cache struct {
	mu    sync.Mutex
	cap   int
	items map[string]*list.Element
	order *list.List
}

type cacheEntry struct {
	key   string
	value any
}

// NewCache 创建缓存。
func NewCache(capacity int) *Cache {
	if capacity < 16 {
		capacity = 16
	}
	return &Cache{cap: capacity, items: map[string]*list.Element{}, order: list.New()}
}

// Get 读缓存。
func (c *Cache) Get(key string) (any, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if el, ok := c.items[key]; ok {
		c.order.MoveToFront(el)
		return el.Value.(*cacheEntry).value, true
	}
	return nil, false
}

// Put 写缓存。
func (c *Cache) Put(key string, value any) {
	if key == "" || value == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if el, ok := c.items[key]; ok {
		el.Value.(*cacheEntry).value = value
		c.order.MoveToFront(el)
		return
	}
	el := c.order.PushFront(&cacheEntry{key: key, value: value})
	c.items[key] = el
	for c.order.Len() > c.cap {
		last := c.order.Back()
		if last == nil {
			break
		}
		c.order.Remove(last)
		delete(c.items, last.Value.(*cacheEntry).key)
	}
}

// Clear 清空缓存。
func (c *Cache) Clear() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.items = map[string]*list.Element{}
	c.order = list.New()
}

// LocalStore 从 data/seed CSV 加载特征快照。
type LocalStore struct {
	mu       sync.RWMutex
	dataDir  string
	snapshot model.FeatureSnapshot
}

// NewLocalStore 创建本地特征仓。
func NewLocalStore(dataDir string) *LocalStore {
	return &LocalStore{dataDir: dataDir, snapshot: model.EmptySnapshot()}
}

// Reload 重新加载 CSV。
func (s *LocalStore) Reload() error {
	snapshot, err := loadCSVSnapshot(s.dataDir)
	if err != nil {
		return err
	}
	s.mu.Lock()
	s.snapshot = snapshot
	s.mu.Unlock()
	return nil
}

// Snapshot 当前快照。
func (s *LocalStore) Snapshot() model.FeatureSnapshot {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.snapshot
}

// DramaStat 是剧级统计特征。
type DramaStat struct {
	OnlineDays int     `json:"online_days"`
	Ctr        float64 `json:"ctr"`
	FinishRate float64 `json:"finish_rate"`
}

type storeSlot struct {
	featureVersion string
	asOf           string
	dramas         map[string]DramaStat
	users          map[string]int
}

// ArtifactStore 读取 artifact 里的 feature_store.json。
type ArtifactStore struct {
	mu       sync.RWMutex
	root     string
	cache    *Cache
	registry *artifact.Registry

	ready          bool
	fallback       bool
	source         string
	detail         string
	featureVersion string
	asOf           string
	activeVersion  string
	slots          map[string]*storeSlot
}

// NewArtifactStore 创建 artifact 特征仓。
func NewArtifactStore(root string, cache *Cache, registry *artifact.Registry) *ArtifactStore {
	return &ArtifactStore{root: root, cache: cache, registry: registry, source: "missing", detail: "not_loaded", featureVersion: "none", slots: map[string]*storeSlot{}}
}

// Reload 重新加载 stable/canary 两个版本。
func (a *ArtifactStore) Reload() {
	a.cache.Clear()
	stable := a.registry.Version()
	loaded := map[string]*storeSlot{}
	stableSlot, err := a.loadSlot(stable)
	if err != nil || stableSlot == nil {
		a.mu.Lock()
		a.ready, a.fallback = false, err != nil
		a.source, a.featureVersion, a.asOf, a.slots = "missing", "none", "", map[string]*storeSlot{}
		a.detail = fmt.Sprintf("feature_store.json unavailable for %s", stable)
		a.mu.Unlock()
		return
	}
	loaded[stable] = stableSlot
	if canary := a.registry.CanaryVersion(); canary != "" && canary != stable {
		if canarySlot, err := a.loadSlot(canary); err == nil && canarySlot != nil {
			loaded[canary] = canarySlot
		}
	}
	a.mu.Lock()
	a.ready, a.fallback = true, false
	a.source = "artifact"
	a.featureVersion = stableSlot.featureVersion
	a.asOf = stableSlot.asOf
	a.activeVersion = stable
	a.slots = loaded
	a.detail = "loaded feature_store versions=" + strings.Join(keys(loaded), ",")
	a.mu.Unlock()
}

// Status 返回加载状态。
func (a *ArtifactStore) Status() (ready, fallback bool, source, version, asOf, detail string) {
	a.mu.RLock()
	defer a.mu.RUnlock()
	return a.ready, a.fallback, a.source, a.featureVersion, a.asOf, a.detail
}

// DramaStatFor 取剧统计（带 LRU 缓存）。
func (a *ArtifactStore) DramaStatFor(dramaID, version string) (DramaStat, bool) {
	slot, ok := a.slotFor(version)
	if !ok {
		return DramaStat{}, false
	}
	key := "drama_stats:" + version + ":" + dramaID
	if cached, hit := a.cache.Get(key); hit {
		if stat, ok := cached.(DramaStat); ok {
			return stat, true
		}
		return DramaStat{}, false
	}
	stat, ok := slot.dramas[dramaID]
	if ok {
		a.cache.Put(key, stat)
	}
	return stat, ok
}

// RecentFinishFor 取用户近期完播数（带 LRU 缓存）。
func (a *ArtifactStore) RecentFinishFor(userID, version string) (int, bool) {
	slot, ok := a.slotFor(version)
	if !ok {
		return 0, false
	}
	key := "user_stats:" + version + ":" + userID
	if cached, hit := a.cache.Get(key); hit {
		if value, ok := cached.(int); ok {
			return value, true
		}
	}
	value, ok := slot.users[userID]
	if ok {
		a.cache.Put(key, value)
	}
	return value, ok
}

func (a *ArtifactStore) slotFor(version string) (*storeSlot, bool) {
	a.mu.RLock()
	defer a.mu.RUnlock()
	if !a.ready {
		return nil, false
	}
	if slot, ok := a.slots[version]; ok {
		return slot, true
	}
	slot, ok := a.slots[a.activeVersion]
	return slot, ok
}

func (a *ArtifactStore) loadSlot(version string) (*storeSlot, error) {
	if strings.TrimSpace(version) == "" {
		return nil, fmt.Errorf("empty artifact version")
	}
	path := filepath.Join(a.root, version, "feature_store.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	parsed := struct {
		Format         string               `json:"format"`
		FeatureVersion string               `json:"feature_version"`
		AsOf           string               `json:"as_of"`
		Dramas         map[string]DramaStat `json:"dramas"`
		Users          map[string]struct {
			RecentFinishCnt int `json:"recent_finish_cnt"`
		} `json:"users"`
	}{}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return nil, err
	}
	if parsed.Format != "feature_store_v1" {
		return nil, fmt.Errorf("unsupported feature_store format in %s", version)
	}
	users := map[string]int{}
	for id, stat := range parsed.Users {
		users[id] = stat.RecentFinishCnt
	}
	return &storeSlot{featureVersion: parsed.FeatureVersion, asOf: parsed.AsOf, dramas: parsed.Dramas, users: users}, nil
}

func keys[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for key := range m {
		out = append(out, key)
	}
	sort.Strings(out)
	return out
}

func loadCSVSnapshot(dataDir string) (model.FeatureSnapshot, error) {
	users, err := loadUsers(filepath.Join(dataDir, "users.csv"))
	if err != nil {
		return model.EmptySnapshot(), err
	}
	dramas, err := loadDramas(filepath.Join(dataDir, "dramas.csv"))
	if err != nil {
		return model.EmptySnapshot(), err
	}
	episodes, err := loadEpisodes(filepath.Join(dataDir, "episodes.csv"))
	if err != nil {
		return model.EmptySnapshot(), err
	}
	progress, err := loadProgress(filepath.Join(dataDir, "history.csv"))
	if err != nil {
		return model.EmptySnapshot(), err
	}
	return model.FeatureSnapshot{
		Users: users, Dramas: dramas, EpisodesByDrama: episodes, ProgressByUser: progress,
		GenreAffinityByUser: buildAffinity(users, dramas, progress), LoadedAt: time.Now(),
	}, nil
}

func loadUsers(path string) (map[string]model.UserProfile, error) {
	rows, err := readRows(path)
	if err != nil {
		return nil, err
	}
	users := map[string]model.UserProfile{}
	for _, row := range rows {
		id := row["user_id"]
		users[id] = model.UserProfile{
			ID: id, Gender: row["gender"], AgeBucket: row["age_bucket"], CityLevel: row["city_level"],
			DeclaredGenres: splitList(row["declared_genres"]), NewsInterestTags: splitList(row["news_interest_tags"]),
			ActiveDays1: atoi(row["active_days_1d"]), ActiveDays7: atoi(row["active_days_7d"]),
			ActiveDays30: atoi(row["active_days_30d"]), FollowRate: atof(row["follow_rate"]),
			LongTermDramaIDs: splitList(row["long_term_drama_ids"]), SessionDramaIDs: splitList(row["session_drama_ids"]),
		}
	}
	return users, nil
}

func loadDramas(path string) (map[string]model.Drama, error) {
	rows, err := readRows(path)
	if err != nil {
		return nil, err
	}
	dramas := map[string]model.Drama{}
	for _, row := range rows {
		onlineTime, _ := time.Parse("2006-01-02", row["online_time"])
		dramas[row["drama_id"]] = model.Drama{
			ID: row["drama_id"], Title: row["title"], Genre: row["genre"], SeriesStatus: row["series_status"],
			OnlineTime: onlineTime, HeatPrior: atof(row["heat_prior"]), EpisodeCount: atoi(row["episode_count"]),
			IsNew: atoi(row["is_new"]) == 1,
		}
	}
	return dramas, nil
}

func loadEpisodes(path string) (map[string][]model.Episode, error) {
	rows, err := readRows(path)
	if err != nil {
		return nil, err
	}
	byDrama := map[string][]model.Episode{}
	for _, row := range rows {
		episode := model.Episode{
			ID: row["episode_id"], DramaID: row["drama_id"], EpNo: atoi(row["ep_no"]),
			DurationMs: int64(atoi(row["duration_ms"])), Title: row["title"],
		}
		byDrama[episode.DramaID] = append(byDrama[episode.DramaID], episode)
	}
	for _, episodes := range byDrama {
		model.SortEpisodes(episodes)
	}
	return byDrama, nil
}

func loadProgress(path string) (map[string]map[string]int, error) {
	rows, err := readRows(path)
	if err != nil {
		return nil, err
	}
	progress := map[string]map[string]int{}
	for _, row := range rows {
		userID, dramaID := row["user_id"], row["drama_id"]
		if progress[userID] == nil {
			progress[userID] = map[string]int{}
		}
		if value := atoi(row["progress_ep"]); value > progress[userID][dramaID] {
			progress[userID][dramaID] = value
		}
	}
	return progress, nil
}

func buildAffinity(users map[string]model.UserProfile, dramas map[string]model.Drama, progress map[string]map[string]int) map[string]map[string]float64 {
	result := map[string]map[string]float64{}
	for _, user := range users {
		weights := map[string]float64{}
		for _, genre := range user.DeclaredGenres {
			weights[genre] += 1.0
		}
		for _, id := range user.LongTermDramaIDs {
			if drama, ok := dramas[id]; ok {
				weights[drama.Genre] += 0.55
			}
		}
		for _, id := range user.SessionDramaIDs {
			if drama, ok := dramas[id]; ok {
				weights[drama.Genre] += 0.8
			}
		}
		for id := range progress[user.ID] {
			if drama, ok := dramas[id]; ok {
				weights[drama.Genre] += 0.25
			}
		}
		max := 1.0
		for _, value := range weights {
			if value > max {
				max = value
			}
		}
		for genre, value := range weights {
			weights[genre] = math_Min(1.0, value/max)
		}
		result[user.ID] = weights
	}
	return result
}

func readRows(path string) ([]map[string]string, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("missing csv: %w", err)
	}
	defer file.Close()
	reader := csv.NewReader(file)
	reader.FieldsPerRecord = -1
	records, err := reader.ReadAll()
	if err != nil {
		return nil, err
	}
	if len(records) == 0 {
		return nil, nil
	}
	header := records[0]
	rows := make([]map[string]string, 0, len(records)-1)
	for _, record := range records[1:] {
		row := map[string]string{}
		for i, column := range header {
			if i < len(record) {
				row[column] = record[i]
			}
		}
		rows = append(rows, row)
	}
	return rows, nil
}

func splitList(value string) []string {
	if strings.TrimSpace(value) == "" {
		return []string{}
	}
	out := []string{}
	for _, part := range strings.Split(value, "|") {
		if trimmed := strings.TrimSpace(part); trimmed != "" {
			out = append(out, trimmed)
		}
	}
	return out
}

func atoi(value string) int {
	parsed, err := strconv.Atoi(strings.TrimSpace(value))
	if err != nil {
		return 0
	}
	return parsed
}

func atof(value string) float64 {
	parsed, err := strconv.ParseFloat(strings.TrimSpace(value), 64)
	if err != nil {
		return 0
	}
	return parsed
}

func math_Min(a, b float64) float64 {
	if a < b {
		return a
	}
	return b
}
