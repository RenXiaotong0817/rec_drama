// Package metrics 提供请求级指标（与 Java InMemoryMetrics 对齐）。
//
// 模块：可观测性
// 作用：累计请求/降级/空结果/延迟直方图，输出 JSON 快照与 Prometheus 文本。
package metrics

import (
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"
)

var latencyBoundsMs = []float64{5, 10, 25, 50, 100, 250, 500}

const maxSamples = 2000

type labelState struct {
	requests   int64
	degraded   int64
	empty      int64
	latencySum int64
	latencyCnt int64
	hist       []int64
}

// Facade 是指标接口。
type Facade interface {
	Record(latencyMs int64, degraded, empty bool, channel, bucket string)
	Snapshot() map[string]any
	PrometheusText() string
	SetArtifactVersions(stable, canary string)
}

// InMemory 是进程内实现。
type InMemory struct {
	mu       sync.Mutex
	started  time.Time
	requests int64
	degraded int64
	empty    int64
	latSum   int64
	labels   map[string]*labelState
	samples  []int64
	stable   string
	canary   string
}

// New 创建空指标。
func New() *InMemory {
	return &InMemory{
		started: time.Now(), labels: map[string]*labelState{},
		samples: make([]int64, 0, maxSamples), stable: "none",
	}
}

// Record 记一次请求。
func (m *InMemory) Record(latencyMs int64, degraded, empty bool, channel, bucket string) {
	key := sanitize(channel) + "|" + sanitize(bucket)
	m.mu.Lock()
	defer m.mu.Unlock()
	m.requests++
	m.latSum += latencyMs
	state, ok := m.labels[key]
	if !ok {
		state = &labelState{hist: make([]int64, len(latencyBoundsMs)+1)}
		m.labels[key] = state
	}
	state.requests++
	state.latencySum += latencyMs
	state.latencyCnt++
	state.hist[bucketIndex(latencyMs)]++
	if degraded {
		m.degraded++
		state.degraded++
	}
	if empty {
		m.empty++
		state.empty++
	}
	m.samples = append(m.samples, latencyMs)
	if len(m.samples) > maxSamples {
		m.samples = m.samples[len(m.samples)-maxSamples:]
	}
}

// SetArtifactVersions 设置当前 artifact 版本标签。
func (m *InMemory) SetArtifactVersions(stable, canary string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if strings.TrimSpace(stable) == "" {
		stable = "none"
	}
	m.stable = stable
	m.canary = canary
}

// Snapshot 输出 JSON 快照。
func (m *InMemory) Snapshot() map[string]any {
	m.mu.Lock()
	defer m.mu.Unlock()
	total := m.requests
	avg := 0.0
	if total > 0 {
		avg = float64(m.latSum) / float64(total)
	}
	degradeRate, emptyRate := 0.0, 0.0
	if total > 0 {
		degradeRate = round(float64(m.degraded) / float64(total))
		emptyRate = round(float64(m.empty) / float64(total))
	}
	body := map[string]any{
		"requests": total, "degraded": m.degraded, "empty": m.empty,
		"degrade_rate": degradeRate, "empty_rate": emptyRate,
		"avg_latency_ms": round(avg), "p99_latency_ms": m.percentileLocked(0.99),
		"uptime_ms": time.Since(m.started).Milliseconds(), "stable_version": m.stable,
	}
	if m.canary != "" {
		body["canary_version"] = m.canary
	}
	return body
}

// PrometheusText 输出 exposition 文本。
func (m *InMemory) PrometheusText() string {
	m.mu.Lock()
	defer m.mu.Unlock()
	var out strings.Builder
	out.WriteString("# HELP rec_requests_total Total recommendation requests.\n# TYPE rec_requests_total counter\n")
	for key, state := range m.labels {
		channel, bucket := splitKey(key)
		fmt.Fprintf(&out, "rec_requests_total{channel=%q,bucket=%q} %d\n", channel, bucket, state.requests)
	}
	out.WriteString("# HELP rec_degraded_total Degraded recommendation responses.\n# TYPE rec_degraded_total counter\n")
	for key, state := range m.labels {
		channel, bucket := splitKey(key)
		fmt.Fprintf(&out, "rec_degraded_total{channel=%q,bucket=%q} %d\n", channel, bucket, state.degraded)
	}
	out.WriteString("# HELP rec_empty_total Empty recommendation responses.\n# TYPE rec_empty_total counter\n")
	for key, state := range m.labels {
		channel, bucket := splitKey(key)
		fmt.Fprintf(&out, "rec_empty_total{channel=%q,bucket=%q} %d\n", channel, bucket, state.empty)
	}
	out.WriteString("# HELP rec_latency_ms Recommendation latency in milliseconds.\n# TYPE rec_latency_ms histogram\n")
	for key, state := range m.labels {
		channel, bucket := splitKey(key)
		cumulative := int64(0)
		for i, bound := range latencyBoundsMs {
			cumulative += state.hist[i]
			fmt.Fprintf(&out, "rec_latency_ms_bucket{le=%q,channel=%q,bucket=%q} %d\n",
				trim(bound), channel, bucket, cumulative)
		}
		cumulative += state.hist[len(latencyBoundsMs)]
		fmt.Fprintf(&out, "rec_latency_ms_bucket{le=\"+Inf\",channel=%q,bucket=%q} %d\n", channel, bucket, cumulative)
		fmt.Fprintf(&out, "rec_latency_ms_sum{channel=%q,bucket=%q} %d\n", channel, bucket, state.latencySum)
		fmt.Fprintf(&out, "rec_latency_ms_count{channel=%q,bucket=%q} %d\n", channel, bucket, state.latencyCnt)
	}
	out.WriteString("# HELP rec_artifact_info Currently loaded artifact versions.\n# TYPE rec_artifact_info gauge\n")
	fmt.Fprintf(&out, "rec_artifact_info{version=%q,role=\"stable\"} 1\n", escape(m.stable))
	if m.canary != "" {
		fmt.Fprintf(&out, "rec_artifact_info{version=%q,role=\"canary\"} 1\n", escape(m.canary))
	}
	return out.String()
}

// RuntimeMs 返回进程存活时间（测试/调试用）。
func (m *InMemory) RuntimeMs() int64 { return time.Since(m.started).Milliseconds() }

func (m *InMemory) percentileLocked(q float64) int64 {
	if len(m.samples) == 0 {
		return 0
	}
	sorted := append([]int64(nil), m.samples...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })
	index := int(float64(len(sorted))*q+0.999999) - 1
	if index < 0 {
		index = 0
	}
	if index >= len(sorted) {
		index = len(sorted) - 1
	}
	return sorted[index]
}

func bucketIndex(latencyMs int64) int {
	for i, bound := range latencyBoundsMs {
		if float64(latencyMs) <= bound {
			return i
		}
	}
	return len(latencyBoundsMs)
}

func splitKey(key string) (string, string) {
	parts := strings.SplitN(key, "|", 2)
	if len(parts) == 2 {
		return parts[0], parts[1]
	}
	return key, "unknown"
}

func sanitize(value string) string {
	value = strings.TrimSpace(value)
	if value == "" {
		return "unknown"
	}
	var b strings.Builder
	for _, r := range value {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9',
			r == '_', r == '.', r == '=', r == ';', r == '-':
			b.WriteRune(r)
		default:
			b.WriteRune('_')
		}
	}
	return b.String()
}

func round(v float64) float64 {
	return float64(int64(v*10000+0.5)) / 10000
}

func trim(v float64) string {
	if v == float64(int64(v)) {
		return fmt.Sprintf("%d", int64(v))
	}
	return fmt.Sprintf("%g", v)
}

func escape(v string) string {
	return strings.ReplaceAll(strings.ReplaceAll(v, "\\", "\\\\"), "\"", "\\\"")
}
