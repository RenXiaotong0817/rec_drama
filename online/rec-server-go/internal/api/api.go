// Package api 暴露 HTTP 接口。
//
// 模块：推荐 HTTP 接口
// 作用：与 Java 版端点对齐：/health、/api/v1/version、/api/v1/metrics、/metrics、
// POST /api/v1/recommend、POST /admin/reload。
package api

import (
	"encoding/json"
	"errors"
	"net/http"
	"time"

	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/metrics"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/service"
)

// Server 组装路由。
type Server struct {
	recommender *service.Recommender
	metrics     metrics.Facade
	adminToken  string
}

// New 创建 HTTP 服务。
func New(recommender *service.Recommender, facade metrics.Facade, adminToken string) *Server {
	return &Server{recommender: recommender, metrics: facade, adminToken: adminToken}
}

// Handler 返回路由。
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/health", s.health)
	mux.HandleFunc("/api/v1/version", s.version)
	mux.HandleFunc("/api/v1/metrics", s.metricsJSON)
	mux.HandleFunc("/metrics", s.metricsProm)
	mux.HandleFunc("/api/v1/recommend", s.recommend)
	mux.HandleFunc("/admin/reload", s.reload)
	return withJSONErrors(mux)
}

func (s *Server) health(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.recommender.Health())
}

func (s *Server) version(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.recommender.VersionInfo())
}

func (s *Server) metricsJSON(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.metrics.Snapshot())
}

func (s *Server) metricsProm(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	_, _ = w.Write([]byte(s.metrics.PrometheusText()))
}

func (s *Server) recommend(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		writeError(w, http.StatusMethodNotAllowed, "method_not_allowed", "POST required")
		return
	}
	var request service.Request
	if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
		writeError(w, http.StatusBadRequest, "bad_request", "invalid JSON body")
		return
	}
	response, err := s.recommender.Recommend(request)
	if err != nil {
		var bad *service.BadRequest
		if errors.As(err, &bad) {
			writeError(w, http.StatusBadRequest, "bad_request", bad.Error())
			return
		}
		writeError(w, http.StatusInternalServerError, "internal_error", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, response)
}

func (s *Server) reload(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		writeError(w, http.StatusMethodNotAllowed, "method_not_allowed", "POST required")
		return
	}
	if r.Header.Get("X-Admin-Token") != s.adminToken {
		writeError(w, http.StatusUnauthorized, "unauthorized", "invalid admin token")
		return
	}
	if err := s.recommender.Reload(); err != nil {
		writeError(w, http.StatusInternalServerError, "internal_error", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, s.recommender.ReloadInfo())
}

func writeJSON(w http.ResponseWriter, status int, body any) {
	w.Header().Set("Content-Type", "application/json;charset=UTF-8")
	w.WriteHeader(status)
	encoder := json.NewEncoder(w)
	encoder.SetEscapeHTML(false)
	_ = encoder.Encode(body)
}

func writeError(w http.ResponseWriter, status int, code, message string) {
	writeJSON(w, status, map[string]any{
		"error": code, "message": message, "ts": time.Now().UTC().Format(time.RFC3339Nano),
	})
}

func withJSONErrors(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer func() {
			if recovered := recover(); recovered != nil {
				writeError(w, http.StatusInternalServerError, "internal_error", "unexpected server error")
			}
		}()
		next.ServeHTTP(w, r)
	})
}
