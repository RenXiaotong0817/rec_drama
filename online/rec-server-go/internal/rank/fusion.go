// 模块：决策融合
// 作用：与 Java DecisionFusion 对齐：加载 decision_model.json 线性权重融合多任务分。
package rank

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/artifact"
)

type fusionSlot struct {
	modelVersion string
	trainLabel   string
	weights      map[string]float64
	bias         float64
}

// DecisionFusion 决策融合。
type DecisionFusion struct {
	root     string
	registry *artifact.Registry

	ready         bool
	fallback      bool
	source        string
	modelVersion  string
	detail        string
	trainLabel    string
	activeVersion string
	slots         map[string]*fusionSlot
}

// NewDecisionFusion 创建决策融合。
func NewDecisionFusion(root string, registry *artifact.Registry) *DecisionFusion {
	return &DecisionFusion{root: root, registry: registry, source: "exp_rank_fusion", modelVersion: "none", detail: "not_loaded", slots: map[string]*fusionSlot{}}
}

// Reload 重新加载。
func (d *DecisionFusion) Reload() {
	stable := d.registry.Version()
	loaded := map[string]*fusionSlot{}
	stableSlot, err := d.loadSlot(stable)
	if err != nil || stableSlot == nil {
		d.ready, d.fallback, d.source, d.detail = false, err != nil, "exp_rank_fusion", "decision_model.json unavailable for "+stable
		d.slots = map[string]*fusionSlot{}
		return
	}
	loaded[stable] = stableSlot
	if canary := d.registry.CanaryVersion(); canary != "" && canary != stable {
		if canarySlot, err := d.loadSlot(canary); err == nil && canarySlot != nil {
			loaded[canary] = canarySlot
		}
	}
	d.ready, d.fallback, d.source = true, false, "learned_linear"
	d.activeVersion, d.slots = stable, loaded
	d.modelVersion, d.trainLabel = stableSlot.modelVersion, stableSlot.trainLabel
	d.detail = "loaded decision_model versions=" + strings.Join(fusionKeys(loaded), ",")
}

// Status 状态。
func (d *DecisionFusion) Status() (ready, fallback bool, source, modelVersion, trainLabel, detail string) {
	if !d.ready {
		return d.ready, d.fallback, "exp_rank_fusion", d.modelVersion, d.trainLabel, d.detail
	}
	return d.ready, d.fallback, d.source, d.modelVersion, d.trainLabel, d.detail
}

// Fuse 融合多任务分。
func (d *DecisionFusion) Fuse(taskScores map[string]float64, version string) (float64, error) {
	slot := d.slotFor(version)
	if slot == nil {
		return 0, fmt.Errorf("decision model slot missing for %s", version)
	}
	total := slot.bias
	for _, task := range defaultTasks {
		total += slot.weights[task] * taskScores[task]
	}
	return total, nil
}

func (d *DecisionFusion) slotFor(version string) *fusionSlot {
	if slot, ok := d.slots[version]; ok {
		return slot
	}
	return d.slots[d.activeVersion]
}

func (d *DecisionFusion) loadSlot(version string) (*fusionSlot, error) {
	if strings.TrimSpace(version) == "" || version == "mock-0.1.0" {
		return nil, nil
	}
	raw, err := os.ReadFile(filepath.Join(d.root, version, "decision_model.json"))
	if err != nil {
		return nil, nil
	}
	parsed := struct {
		Format       string             `json:"format"`
		ModelVersion string             `json:"model_version"`
		TrainLabel   string             `json:"train_label"`
		Weights      map[string]float64 `json:"weights"`
		Bias         float64            `json:"bias"`
	}{}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return nil, err
	}
	if parsed.Format != "decision_linear_v1" {
		return nil, fmt.Errorf("unsupported decision model format in %s", version)
	}
	weights := map[string]float64{}
	for _, task := range defaultTasks {
		weights[task] = parsed.Weights[task]
	}
	return &fusionSlot{modelVersion: parsed.ModelVersion, trainLabel: parsed.TrainLabel, weights: weights, bias: parsed.Bias}, nil
}

func fusionKeys(m map[string]*fusionSlot) []string {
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
