// 模块：服务入口
// 作用：解析配置、装配组件、启动 HTTP 服务并优雅退出。
package main

import (
	"context"
	"flag"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/api"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/config"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/metrics"
	"github.com/RenXiaotong0817/rec_drama/online/rec-server-go/internal/service"
)

func main() {
	configPath := flag.String("config", defaultConfigPath(), "path to application.yml")
	flag.Parse()

	cfg := config.Load(*configPath)
	facade := metrics.New()
	recommender, err := service.New(cfg, facade)
	if err != nil {
		log.Fatalf("failed to start recommendation service: %v", err)
	}

	server := &http.Server{
		Addr:              cfg.Addr,
		Handler:           api.New(recommender, facade, cfg.AdminToken).Handler(),
		ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	go func() {
		log.Printf("rec-server-go listening on %s (data_dir=%s artifacts_dir=%s)",
			cfg.Addr, cfg.DataDir, cfg.ArtifactsDir)
		if err := server.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("http server failed: %v", err)
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	<-stop
	log.Printf("shutting down rec-server-go")
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := server.Shutdown(ctx); err != nil {
		log.Printf("graceful shutdown failed: %v", err)
	}
}

func defaultConfigPath() string {
	if value := os.Getenv("REC_CONFIG"); value != "" {
		return value
	}
	if _, err := os.Stat("./conf/local/application.yml"); err == nil {
		return "./conf/local/application.yml"
	}
	return "./online/rec-server-java/src/main/resources/application.yml"
}
