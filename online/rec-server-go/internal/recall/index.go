// Package recall 实现在线多路召回。
//
// 模块：向量索引
// 作用：加载 hnsw_index.json / item_vectors.json / user_vectors.json，提供近邻检索。
package recall

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/artifact"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/model"
)

type indexSlot struct {
	indexType    string
	indexVersion string
	dimension    int
	vectorSource string
	ids          []string
	vectors      [][]float64
	graph        [][]int
	efSearch     int
	itemVectors  map[string][]float64
	userVectors  map[string][]float64
}

func (s *indexSlot) dropNonPositive() bool { return s.vectorSource == "genre_onehot" }

// IndexHolder 持有 stable/canary 向量索引。
type IndexHolder struct {
	root          string
	registry      *artifact.Registry
	ready         bool
	fallback      bool
	indexType     string
	indexVersion  string
	detail        string
	dimension     int
	activeVersion string
	slots         map[string]*indexSlot
}

// NewIndexHolder 创建索引持有者。
func NewIndexHolder(root string, registry *artifact.Registry) *IndexHolder {
	return &IndexHolder{root: root, registry: registry, indexType: "genre_space", indexVersion: "none", detail: "not_loaded", slots: map[string]*indexSlot{}}
}

// Reload 重新加载索引。
func (h *IndexHolder) Reload() {
	stable := h.registry.Version()
	loaded := map[string]*indexSlot{}
	stableSlot, err := h.loadSlot(stable)
	if err != nil || stableSlot == nil {
		h.ready, h.fallback = false, err != nil
		h.indexType, h.indexVersion, h.detail = "genre_space", "none", "no vector index in artifact "+stable
		h.slots = map[string]*indexSlot{}
		return
	}
	loaded[stable] = stableSlot
	if canary := h.registry.CanaryVersion(); canary != "" && canary != stable {
		if canarySlot, err := h.loadSlot(canary); err == nil && canarySlot != nil {
			loaded[canary] = canarySlot
		}
	}
	h.ready, h.fallback = true, false
	h.activeVersion = stable
	h.slots = loaded
	h.indexType = stableSlot.indexType
	h.indexVersion = stableSlot.indexVersion
	h.dimension = stableSlot.dimension
	h.detail = "loaded vector index versions=" + strings.Join(slotKeys(loaded), ",")
}

// Status 状态查询。
func (h *IndexHolder) Status() (ready, fallback bool, indexType, version, detail string, dimension int) {
	return h.ready, h.fallback, h.indexType, h.indexVersion, h.detail, h.dimension
}

// UserVector 取用户向量。
func (h *IndexHolder) UserVector(userID, version string) ([]float64, bool) {
	slot := h.slotFor(version)
	if slot == nil || len(slot.userVectors) == 0 {
		return nil, false
	}
	vec, ok := slot.userVectors[userID]
	return vec, ok
}

// MeanItemVectors 取历史剧向量的均值（L2 归一化）。
func (h *IndexHolder) MeanItemVectors(dramaIDs []string, version string) ([]float64, bool) {
	slot := h.slotFor(version)
	if slot == nil || len(slot.itemVectors) == 0 {
		return nil, false
	}
	var acc []float64
	count := 0
	for _, id := range dramaIDs {
		vec, ok := slot.itemVectors[id]
		if !ok {
			continue
		}
		if acc == nil {
			acc = make([]float64, len(vec))
		}
		if len(vec) != len(acc) {
			continue
		}
		for i := range acc {
			acc[i] += vec[i]
		}
		count++
	}
	if acc == nil || count == 0 {
		return nil, false
	}
	for i := range acc {
		acc[i] /= float64(count)
	}
	return normalize(acc), true
}

// Search 近邻检索。
func (h *IndexHolder) Search(query []float64, topK int, version, channel string) []model.ScoredDrama {
	slot := h.slotFor(version)
	if slot == nil || len(query) != slot.dimension || topK <= 0 {
		return nil
	}
	hits := hnswSearch(slot, query, topK)
	out := make([]model.ScoredDrama, 0, len(hits))
	for _, hit := range hits {
		if slot.dropNonPositive() && hit.Score <= 0 {
			continue
		}
		out = append(out, model.ScoredDrama{DramaID: hit.ID, Score: hit.Score, Channel: channel})
	}
	return out
}

// Dimension 维度。
func (h *IndexHolder) Dimension() int { return h.dimension }

// Ready 是否可用。
func (h *IndexHolder) Ready() bool { return h.ready }

func (h *IndexHolder) slotFor(version string) *indexSlot {
	if slot, ok := h.slots[version]; ok {
		return slot
	}
	return h.slots[h.activeVersion]
}

func (h *IndexHolder) loadSlot(version string) (*indexSlot, error) {
	if strings.TrimSpace(version) == "" || version == "mock-0.1.0" {
		return nil, nil
	}
	dir := filepath.Join(h.root, version)
	userVectors := readIDVectors(filepath.Join(dir, "user_vectors.json"))
	vectorSource := "genre_onehot"
	if raw, err := os.ReadFile(filepath.Join(dir, "index_manifest.json")); err == nil {
		manifest := map[string]any{}
		if json.Unmarshal(raw, &manifest) == nil {
			if source, ok := manifest["vector_source"].(string); ok && source != "" {
				vectorSource = source
			}
		}
	}
	if slot, err := loadHNSW(filepath.Join(dir, "hnsw_index.json"), userVectors, vectorSource); err != nil {
		return nil, err
	} else if slot != nil {
		return slot, nil
	}
	if slot, err := loadBruteVectors(filepath.Join(dir, "item_vectors.json"), "local-brute-"+version, userVectors, vectorSource); err != nil {
		return nil, err
	} else if slot != nil {
		return slot, nil
	}
	return nil, nil
}

func readIDVectors(path string) map[string][]float64 {
	raw, err := os.ReadFile(path)
	if err != nil {
		return map[string][]float64{}
	}
	parsed := map[string][]float64{}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return map[string][]float64{}
	}
	for id, vec := range parsed {
		parsed[id] = normalize(vec)
	}
	return parsed
}

func loadHNSW(path string, userVectors map[string][]float64, vectorSource string) (*indexSlot, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil
	}
	p := struct {
		Format       string      `json:"format"`
		IndexVersion string      `json:"index_version"`
		IndexType    string      `json:"index_type"`
		Dimension    int         `json:"dimension"`
		EfSearch     int         `json:"ef_search"`
		IDs          []string    `json:"ids"`
		Vectors      [][]float64 `json:"vectors"`
		Graph        [][]int     `json:"graph"`
	}{}
	if err := json.Unmarshal(raw, &p); err != nil {
		return nil, err
	}
	if p.Format != "hnsw_v1" {
		return nil, fmt.Errorf("unsupported hnsw format")
	}
	items := map[string][]float64{}
	for i, id := range p.IDs {
		items[id] = p.Vectors[i]
	}
	efSearch := p.EfSearch
	if efSearch <= 0 {
		efSearch = 32
	}
	return &indexSlot{
		indexType: p.IndexType, indexVersion: p.IndexVersion, dimension: p.Dimension,
		vectorSource: vectorSource, ids: p.IDs, vectors: p.Vectors, graph: p.Graph,
		efSearch: efSearch, itemVectors: items, userVectors: userVectors,
	}, nil
}

func loadBruteVectors(path, version string, userVectors map[string][]float64, vectorSource string) (*indexSlot, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil
	}
	parsed := map[string][]float64{}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return nil, err
	}
	ids := make([]string, 0, len(parsed))
	for id := range parsed {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	vectors := make([][]float64, 0, len(ids))
	for _, id := range ids {
		vectors = append(vectors, parsed[id])
	}
	dim := 0
	if len(vectors) > 0 {
		dim = len(vectors[0])
	}
	return &indexSlot{
		indexType: "brute", indexVersion: version, dimension: dim, vectorSource: vectorSource,
		ids: ids, vectors: vectors, itemVectors: parsed, userVectors: userVectors, efSearch: 32,
	}, nil
}

type hit struct {
	ID    string
	Score float64
}

func hnswSearch(slot *indexSlot, query []float64, topK int) []hit {
	if len(slot.ids) == 0 || topK <= 0 {
		return nil
	}
	hasEdges := false
	for _, neighbors := range slot.graph {
		if len(neighbors) > 0 {
			hasEdges = true
			break
		}
	}
	if !hasEdges {
		return bruteSearch(slot, query, topK)
	}

	normalized := normalize(query)
	best := javaFloorModString(slot.ids[0], len(slot.ids))
	bestScore := dot(normalized, slot.vectors[best])
	visited := map[int]bool{best: true}
	for improved := true; improved; {
		improved = false
		for _, neighbor := range slot.graph[best] {
			if visited[neighbor] {
				continue
			}
			visited[neighbor] = true
			score := dot(normalized, slot.vectors[neighbor])
			if score > bestScore {
				bestScore, best, improved = score, neighbor, true
			}
		}
	}

	ef := slot.efSearch
	if ef < 1 {
		ef = 1
	}
	// explore 用最大堆（分数降序、下标升序），与 Java PriorityQueue 的顺序对齐。
	explore := []node{{index: best, score: bestScore}}
	top := []node{}
	seen := map[int]bool{best: true}
	for len(explore) > 0 {
		current := explore[0]
		explore = explore[1:]
		if len(top) >= ef && current.score < top[0].score {
			break
		}
		top = pushTop(top, current, ef)
		for _, neighbor := range slot.graph[current.index] {
			if seen[neighbor] {
				continue
			}
			seen[neighbor] = true
			score := dot(normalized, slot.vectors[neighbor])
			candidate := node{index: neighbor, score: score}
			if len(top) < ef || score > top[0].score {
				explore = pushExplore(explore, candidate)
				top = pushTop(top, candidate, ef)
			}
		}
	}
	hits := make([]hit, 0, len(top))
	for _, n := range top {
		hits = append(hits, hit{ID: slot.ids[n.index], Score: n.score})
	}
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].Score == hits[j].Score {
			return hits[i].ID < hits[j].ID
		}
		return hits[i].Score > hits[j].Score
	})
	if len(hits) > topK {
		hits = hits[:topK]
	}
	return hits
}

type node struct {
	index int
	score float64
}

// topLess 定义 top 小顶堆的升序：分数升序，同分按下标升序。
func topLess(left, right node) bool {
	if left.score == right.score {
		return left.index < right.index
	}
	return left.score < right.score
}

// exploreLess 定义 explore 的升序：分数降序，同分按下标升序。
func exploreLess(left, right node) bool {
	if left.score == right.score {
		return left.index < right.index
	}
	return left.score > right.score
}

func insertSorted(items []node, candidate node, less func(a, b node) bool) []node {
	position := len(items)
	for position > 0 && less(candidate, items[position-1]) {
		position--
	}
	items = append(items, node{})
	copy(items[position+1:], items[position:])
	items[position] = candidate
	return items
}

// pushTop 维护 top 小顶堆，超上限时丢掉最小（分数最低、下标最大）。
func pushTop(top []node, candidate node, limit int) []node {
	top = insertSorted(top, candidate, topLess)
	if len(top) > limit {
		top = top[1:]
	}
	return top
}

// pushExplore 维护 explore 最大堆，队头是分数最高（同分下标最小）的节点。
func pushExplore(explore []node, candidate node) []node {
	return insertSorted(explore, candidate, exploreLess)
}

func bruteSearch(slot *indexSlot, query []float64, topK int) []hit {
	normalized := normalize(query)
	hits := make([]hit, 0, len(slot.ids))
	for i, id := range slot.ids {
		hits = append(hits, hit{ID: id, Score: dot(normalized, slot.vectors[i])})
	}
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].Score == hits[j].Score {
			return hits[i].ID < hits[j].ID
		}
		return hits[i].Score > hits[j].Score
	})
	if len(hits) > topK {
		hits = hits[:topK]
	}
	return hits
}

func normalize(vec []float64) []float64 {
	norm := 0.0
	for _, value := range vec {
		norm += value * value
	}
	if norm <= 0 {
		return make([]float64, len(vec))
	}
	scale := 1.0 / sqrt(norm)
	out := make([]float64, len(vec))
	for i, value := range vec {
		out[i] = value * scale
	}
	return out
}

func dot(a, b []float64) float64 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	sum := 0.0
	for i := 0; i < n; i++ {
		sum += a[i] * b[i]
	}
	return sum
}

func sqrt(v float64) float64 {
	if v <= 0 {
		return 0
	}
	x := v
	for i := 0; i < 40; i++ {
		x = (x + v/x) / 2
	}
	return x
}

func javaFloorModString(value string, mod int) int {
	var hash int32
	for _, r := range []rune(value) {
		if r <= 0xFFFF {
			hash = 31*hash + int32(uint16(r))
			continue
		}
		hash = 31*hash + int32(uint16(r))
	}
	rem := int(hash % int32(mod))
	if rem < 0 {
		rem += mod
	}
	return rem
}

func slotKeys(m map[string]*indexSlot) []string {
	out := make([]string, 0, len(m))
	for key := range m {
		out = append(out, key)
	}
	sort.Strings(out)
	return out
}
