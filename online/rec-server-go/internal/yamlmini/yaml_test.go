package yamlmini

import "testing"

func TestParseNestedMapping(t *testing.T) {
	source := `
version: local-v1
layers:
  rank_fusion:
    salt: rank_fusion_v1
    buckets:
      A:
        traffic: 0.5
        weights:
          click: 0.25
        params:
          use_decision_model: true
  recall_quota:
    salt: recall_quota_v1
    buckets:
      A:
        quotas:
          popular: 30
`
	root, err := Parse(source)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if got := String(root, "version"); got != "local-v1" {
		t.Fatalf("version=%q", got)
	}
	layers := Map(root, "layers")
	rank := Map(Map(layers, "rank_fusion"), "buckets")
	bucket := Map(rank, "A")
	if got := Float(bucket, "traffic"); got != 0.5 {
		t.Fatalf("traffic=%v", got)
	}
	if got := Float(Map(bucket, "weights"), "click"); got != 0.25 {
		t.Fatalf("click weight=%v", got)
	}
	if got := Bool(Map(bucket, "params"), "use_decision_model"); !got {
		t.Fatalf("use_decision_model should be true")
	}
	quotas := Map(Map(Map(layers, "recall_quota"), "buckets"), "A")
	if got := Int(Map(quotas, "quotas"), "popular"); got != 30 {
		t.Fatalf("popular quota=%v", got)
	}
}

func TestParseEmptyFlowList(t *testing.T) {
	root, err := Parse("rec:\n  blacklist-dramas: []\n")
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if got := Strings(Map(root, "rec"), "blacklist-dramas"); len(got) != 0 {
		t.Fatalf("expected empty list, got %v", got)
	}
}

func TestParseInlineComments(t *testing.T) {
	root, err := Parse("a: 1 # note\nb: \"x#y\"\n")
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if got := Int(root, "a"); got != 1 {
		t.Fatalf("a=%v", got)
	}
	if got := String(root, "b"); got != "x#y" {
		t.Fatalf("b=%q", got)
	}
}
