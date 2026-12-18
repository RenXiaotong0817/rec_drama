package experiment

import (
	"os"
	"path/filepath"
	"testing"
)

func writeConfig(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "exp_layers.yaml")
	content := `version: test-v1
layers:
  rank_fusion:
    salt: rank_fusion_v1
    buckets:
      A:
        traffic: 0.5
        weights:
          click: 0.25
          valid_play: 0.30
          finish: 0.25
          next_ep: 0.20
      B:
        traffic: 0.5
        weights:
          click: 0.10
          valid_play: 0.60
          finish: 0.20
          next_ep: 0.10
        params:
          use_decision_model: true
  recall_quota:
    salt: recall_quota_v1
    buckets:
      A:
        traffic: 0.5
        quotas:
          popular: 30
      B:
        traffic: 0.5
        quotas:
          popular: 24
          vector: 38
`
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("write config: %v", err)
	}
	return path
}

func TestSelectIsDeterministic(t *testing.T) {
	service := New(writeConfig(t))
	service.Reload()
	if got := service.Version(); got != "test-v1" {
		t.Fatalf("version=%q", got)
	}
	first := service.Select("u0001")
	second := service.Select("u0001")
	if first.ExpBucket != second.ExpBucket {
		t.Fatalf("bucket unstable: %q vs %q", first.ExpBucket, second.ExpBucket)
	}
	if first.LayerBuckets["rank_fusion"] == "" || first.LayerBuckets["recall_quota"] == "" {
		t.Fatalf("missing layer buckets: %v", first.LayerBuckets)
	}
}

func TestSelectCoversBothBuckets(t *testing.T) {
	service := New(writeConfig(t))
	service.Reload()
	seen := map[string]bool{}
	for i := 0; i < 500; i++ {
		selection := service.Select("u" + string(rune('a'+i%26)) + string(rune('0'+i/26%10)))
		seen[selection.LayerBuckets["rank_fusion"]] = true
	}
	if !seen["A"] || !seen["B"] {
		t.Fatalf("bucket distribution looks broken: %v", seen)
	}
}

func TestDefaultConfigFallback(t *testing.T) {
	service := New(filepath.Join(t.TempDir(), "missing.yaml"))
	service.Reload()
	if got := service.Version(); got != "local-default" {
		t.Fatalf("expected default version, got %q", got)
	}
	selection := service.Select("u0001")
	if len(selection.RankWeights) == 0 || len(selection.RecallQuotas) == 0 {
		t.Fatalf("defaults not applied: %+v", selection)
	}
}
