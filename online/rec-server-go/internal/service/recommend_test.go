package service

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/config"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/metrics"
)

func mustWrite(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", path, err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func fixture(t *testing.T) config.Config {
	t.Helper()
	root := t.TempDir()
	dataDir := filepath.Join(root, "data")
	mustWrite(t, filepath.Join(dataDir, "users.csv"), `user_id,gender,age_bucket,city_level,declared_genres,news_interest_tags,active_days_1d,active_days_7d,active_days_30d,follow_rate,long_term_drama_ids,session_drama_ids
u1,U,18-24,T2,都市,娱乐,1,5,20,0.5,d001,d001
`)
	mustWrite(t, filepath.Join(dataDir, "dramas.csv"), `drama_id,title,genre,series_status,online_time,heat_prior,episode_count,is_new
d001,都市一,都市,完结,2026-01-01,0.8,2,0
d002,古装一,古装,连载,2026-02-01,0.5,2,0
d003,悬疑一,悬疑,连载,2026-03-01,0.3,2,1
`)
	mustWrite(t, filepath.Join(dataDir, "episodes.csv"), `episode_id,drama_id,ep_no,duration_ms,title
d001-e01,d001,1,120000,a
d001-e02,d001,2,120000,b
d002-e01,d002,1,120000,c
d002-e02,d002,2,120000,d
d003-e01,d003,1,120000,e
`)
	mustWrite(t, filepath.Join(dataDir, "history.csv"), `user_id,drama_id,episode_id,progress_ep
u1,d001,d001-e01,1
`)

	artifactsDir := filepath.Join(root, "artifacts")
	mustWrite(t, filepath.Join(artifactsDir, "current"), "ver-test\n")
	mustWrite(t, filepath.Join(artifactsDir, "ver-test", "manifest.json"), `{"model_version":"ver-test","index_version":"index-ver-test","build":{"build_id":"ver-test"}}`)
	mustWrite(t, filepath.Join(artifactsDir, "ver-test", "feature_store.json"), `{"format":"feature_store_v1","feature_version":"fv1","as_of":"20260101","dramas":{"d001":{"online_days":10,"ctr":0.2,"finish_rate":0.3}},"users":{"u1":{"recent_finish_cnt":2}}}`)

	cfg := config.Default()
	cfg.DataDir = dataDir
	cfg.ArtifactsDir = artifactsDir
	cfg.ExperimentConfig = filepath.Join(root, "missing-exp.yaml")
	return cfg
}

func TestRecommendLoadsAndReturnsItems(t *testing.T) {
	cfg := fixture(t)
	recommender, err := New(cfg, metrics.New())
	if err != nil {
		t.Fatalf("bootstrap: %v", err)
	}
	limit := 5
	debug := true
	response, err := recommender.Recommend(Request{UserID: "u1", Channel: "feed", Limit: &limit, Debug: &debug})
	if err != nil {
		t.Fatalf("recommend: %v", err)
	}
	if len(response.Items) == 0 {
		t.Fatalf("expected items, got none (reasons=%v)", response.DegradeReasons)
	}
	if response.ModelVersion != "ver-test" {
		t.Fatalf("model_version=%q", response.ModelVersion)
	}
	if response.ExpBucket == "" {
		t.Fatalf("exp_bucket empty")
	}
	if response.Debug == nil || response.Debug.RecallSizes["popular"] == 0 {
		t.Fatalf("debug missing/recall sizes empty: %+v", response.Debug)
	}
	for _, item := range response.Items {
		if item.DramaID == "" || item.EpisodeID == "" {
			t.Fatalf("invalid item: %+v", item)
		}
	}
}

func TestColdUserFallsBack(t *testing.T) {
	cfg := fixture(t)
	recommender, err := New(cfg, metrics.New())
	if err != nil {
		t.Fatalf("bootstrap: %v", err)
	}
	response, err := recommender.Recommend(Request{UserID: "new_user_001"})
	if err != nil {
		t.Fatalf("recommend: %v", err)
	}
	if len(response.Items) == 0 {
		t.Fatalf("cold user got empty list")
	}
	found := false
	for _, reason := range response.DegradeReasons {
		if reason == "user_profile_miss" {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected user_profile_miss, got %v", response.DegradeReasons)
	}
}

func TestMissingUserIDRejected(t *testing.T) {
	cfg := fixture(t)
	recommender, err := New(cfg, metrics.New())
	if err != nil {
		t.Fatalf("bootstrap: %v", err)
	}
	if _, err := recommender.Recommend(Request{}); err == nil {
		t.Fatalf("expected BadRequest for empty user_id")
	}
}

func TestHealthAndVersion(t *testing.T) {
	cfg := fixture(t)
	recommender, err := New(cfg, metrics.New())
	if err != nil {
		t.Fatalf("bootstrap: %v", err)
	}
	health := recommender.Health()
	if health["status"] != "UP" {
		t.Fatalf("health status=%v", health["status"])
	}
	if health["dramas"].(int) != 3 {
		t.Fatalf("drama count=%v", health["dramas"])
	}
	version := recommender.VersionInfo()
	encoded, err := json.Marshal(version)
	if err != nil {
		t.Fatalf("marshal version: %v", err)
	}
	if len(encoded) == 0 {
		t.Fatalf("empty version info")
	}
}
