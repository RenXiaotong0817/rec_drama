// 模块：生成式召回客户端
// 作用：用标题 embedding 近邻检索（与 nearline local_hash 同方案），在线不调外部 embedding API。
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

const (
	fnvOffset uint64 = 1469598103934665603
	fnvPrime  uint64 = 1099511628211
)

type generativeSlot struct {
	source     string
	version    string
	dimension  int
	embeddings map[string][]float64
}

// GenerativeClient 本地生成式召回。
type GenerativeClient struct {
	root     string
	registry *artifact.Registry
	ready    bool
	source   string
	version  string
	drama    int
	detail   string
	active   string
	slots    map[string]*generativeSlot
}

// NewGenerativeClient 创建客户端。
func NewGenerativeClient(root string, registry *artifact.Registry) *GenerativeClient {
	return &GenerativeClient{root: root, registry: registry, source: "missing", version: "none", detail: "not_loaded", slots: map[string]*generativeSlot{}}
}

// Reload 重新加载索引。
func (g *GenerativeClient) Reload() {
	stable := g.registry.Version()
	loaded := map[string]*generativeSlot{}
	stableSlot, err := g.loadSlot(stable)
	if err != nil || stableSlot == nil {
		g.ready, g.source, g.version, g.drama = false, "missing", "none", 0
		g.detail, g.slots = "generative index missing in artifact "+stable, map[string]*generativeSlot{}
		return
	}
	loaded[stable] = stableSlot
	if canary := g.registry.CanaryVersion(); canary != "" && canary != stable {
		if canarySlot, err := g.loadSlot(canary); err == nil && canarySlot != nil {
			loaded[canary] = canarySlot
		}
	}
	g.ready, g.active, g.slots = true, stable, loaded
	g.source, g.version, g.drama = stableSlot.source, stableSlot.version, len(stableSlot.embeddings)
	g.detail = "loaded generative index versions=" + strings.Join(genSlotKeys(loaded), ",")
}

// Status 状态。
func (g *GenerativeClient) Status() (ready bool, source, version, detail string, dramaCount int) {
	return g.ready, g.source, g.version, g.detail, g.drama
}

// Recall 生成式召回。
func (g *GenerativeClient) Recall(user model.UserProfile, snapshot model.FeatureSnapshot, limit int, version string) []model.ScoredDrama {
	slot := g.slotFor(version)
	if !g.ready || limit <= 0 || slot == nil || len(slot.embeddings) == 0 {
		return nil
	}
	query := g.buildQuery(user, snapshot, slot)
	if query == nil {
		return nil
	}
	hits := make([]model.ScoredDrama, 0)
	for dramaID, vec := range slot.embeddings {
		if _, ok := snapshot.DramaByID(dramaID); !ok {
			continue
		}
		score := dot(query, vec)
		if score <= 0 {
			continue
		}
		hits = append(hits, model.ScoredDrama{DramaID: dramaID, Score: score, Channel: "generative"})
	}
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].Score == hits[j].Score {
			return hits[i].DramaID < hits[j].DramaID
		}
		return hits[i].Score > hits[j].Score
	})
	if len(hits) > limit {
		hits = hits[:limit]
	}
	return hits
}

func (g *GenerativeClient) slotFor(version string) *generativeSlot {
	if slot, ok := g.slots[version]; ok {
		return slot
	}
	return g.slots[g.active]
}

func (g *GenerativeClient) loadSlot(version string) (*generativeSlot, error) {
	if strings.TrimSpace(version) == "" || version == "mock-0.1.0" {
		return nil, nil
	}
	dir := filepath.Join(g.root, version)
	manifestRaw, err := os.ReadFile(filepath.Join(dir, "generative_manifest.json"))
	if err != nil {
		return nil, nil
	}
	embeddingRaw, err := os.ReadFile(filepath.Join(dir, "title_embeddings.json"))
	if err != nil {
		return nil, err
	}
	manifest := struct {
		Source    string `json:"embedding_source"`
		Version   string `json:"version"`
		Dimension int    `json:"dimension"`
	}{}
	if err := json.Unmarshal(manifestRaw, &manifest); err != nil {
		return nil, err
	}
	embeddings := map[string][]float64{}
	if err := json.Unmarshal(embeddingRaw, &embeddings); err != nil {
		return nil, err
	}
	dim := manifest.Dimension
	if dim == 0 && len(embeddings) > 0 {
		for _, vec := range embeddings {
			dim = len(vec)
			break
		}
	}
	if manifest.Source == "" {
		manifest.Source = "local_hash"
	}
	return &generativeSlot{source: manifest.Source, version: manifest.Version, dimension: dim, embeddings: embeddings}, nil
}

func (g *GenerativeClient) buildQuery(user model.UserProfile, snapshot model.FeatureSnapshot, slot *generativeSlot) []float64 {
	if pooled := meanHistory(slot, user); pooled != nil {
		return pooled
	}
	text := queryText(user, snapshot)
	switch slot.source {
	case "local_char_ngram":
		return charNgramEmbed(text, slot.dimension)
	case "local_hash":
		return hashEmbed(text, slot.dimension)
	}
	return nil
}

func meanHistory(slot *generativeSlot, user model.UserProfile) []float64 {
	var acc []float64
	count := 0
	for _, id := range append(append([]string{}, user.SessionDramaIDs...), user.LongTermDramaIDs...) {
		vec, ok := slot.embeddings[id]
		if !ok {
			continue
		}
		if acc == nil {
			acc = make([]float64, len(vec))
		}
		if len(acc) != len(vec) {
			continue
		}
		for i := range acc {
			acc[i] += vec[i]
		}
		count++
	}
	if acc == nil || count == 0 {
		return nil
	}
	for i := range acc {
		acc[i] /= float64(count)
	}
	return normalize(acc)
}

func queryText(user model.UserProfile, snapshot model.FeatureSnapshot) string {
	parts := []string{}
	parts = append(parts, user.DeclaredGenres...)
	appendTitles := func(ids []string) {
		for _, id := range ids {
			if drama, ok := snapshot.DramaByID(id); ok {
				parts = append(parts, drama.Title+"|"+drama.Genre)
			}
		}
	}
	appendTitles(user.SessionDramaIDs)
	appendTitles(user.LongTermDramaIDs)
	if len(parts) == 0 {
		parts = append(parts, "都市")
	}
	return strings.Join(parts, " ")
}

func hashEmbed(text string, dim int) []float64 {
	vec := make([]float64, dim)
	if dim <= 0 {
		return vec
	}
	normalized := strings.TrimSpace(strings.ReplaceAll(text, "|", " "))
	tokens := []string{"empty"}
	if normalized != "" {
		tokens = strings.Fields(normalized)
	}
	for _, token := range tokens {
		for salt := 0; salt < 4; salt++ {
			bucket := int(fnv1a(fmt.Sprintf("%d:%s", salt, token)) % uint64(dim))
			sign := 1.0
			if fnv1a(fmt.Sprintf("sign:%d:%s", salt, token))&1 == 1 {
				sign = -1.0
			}
			vec[bucket] += sign
		}
	}
	return normalize(vec)
}

func charNgramEmbed(text string, dim int) []float64 {
	vec := make([]float64, dim)
	if dim <= 0 {
		return vec
	}
	normalized := strings.TrimSpace(strings.ReplaceAll(text, "|", " "))
	if normalized == "" {
		normalized = "empty"
	}
	runes := []rune(normalized)
	for n := 2; n <= 3; n++ {
		if len(runes) < n {
			continue
		}
		for i := 0; i+n <= len(runes); i++ {
			gram := string(runes[i : i+n])
			for salt := 0; salt < 2; salt++ {
				bucket := int(fnv1a(fmt.Sprintf("ng:%d:%s", salt, gram)) % uint64(dim))
				sign := 1.0
				if fnv1a(fmt.Sprintf("ngsign:%d:%s", salt, gram))&1 == 1 {
					sign = -1.0
				}
				vec[bucket] += sign
			}
		}
	}
	for _, value := range vec {
		if value != 0 {
			return normalize(vec)
		}
	}
	return hashEmbed(normalized, dim)
}

func fnv1a(value string) uint64 {
	hash := uint64(fnvOffset)
	for _, b := range []byte(value) {
		hash ^= uint64(b)
		hash *= fnvPrime
	}
	return hash
}

// FNV1a 导出供精排特征哈希复用。
func FNV1a(value string) uint64 { return fnv1a(value) }

func genSlotKeys(m map[string]*generativeSlot) []string {
	out := make([]string, 0, len(m))
	for key := range m {
		out = append(out, key)
	}
	sort.Strings(out)
	return out
}
