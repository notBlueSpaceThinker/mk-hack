package main

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"cashback/internal/config"
	integrations "cashback/internal/Integrations"
	"cashback/internal/handlers"
	"cashback/internal/repository/postgres"
	"cashback/internal/usecases"
	"github.com/gorilla/mux"
	_ "github.com/jackc/pgx/v5/stdlib"
	"github.com/pressly/goose/v3"
)

func resolveFrontendIndex(configured string) string {
	if configured != "" {
		return configured
	}
	for _, candidate := range []string{"/app/frontend/index.html", "../frontend/index.html", "frontend/index.html"} {
		if _, err := os.Stat(candidate); err == nil {
			return candidate
		}
	}
	return "../frontend/index.html"
}

func main() {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	cfg, err := config.New()
	if err != nil {
		log.Fatalf("cannot parse env: %v", err)
	}

	dsn := fmt.Sprintf(
		"postgres://%s:%s@%s:%d/%s?sslmode=disable",
		cfg.Postgres.User,
		cfg.Postgres.Password,
		cfg.Postgres.Host,
		cfg.Postgres.Port,
		cfg.Postgres.DB,
	)

	db, err := sql.Open("pgx", dsn)
	if err != nil {
		log.Fatalf("open postgres for migrations: %v", err)
	}
	if err := db.PingContext(ctx); err != nil {
		db.Close()
		log.Fatalf("postgres unavailable: %v", err)
	}
	if err := goose.SetDialect("postgres"); err != nil {
		db.Close()
		log.Fatalf("set goose dialect: %v", err)
	}
	if err := goose.Up(db, "migrations"); err != nil {
		db.Close()
		log.Fatalf("run migrations: %v", err)
	}
	_ = db.Close()

	pool, err := postgres.InitPool(ctx, dsn)
	if err != nil {
		log.Fatalf("init postgres pool: %v", err)
	}
	defer pool.Close()

	userRepo := postgres.NewUserRepository(pool)
	mlClient := integrations.NewMLClient(cfg.MLServiceURL)
	svc, err := usecases.New(mlClient, userRepo)
	if err != nil {
		log.Fatalf("init cashback service: %v", err)
	}

	go func() {
		syncCtx, syncCancel := context.WithTimeout(ctx, 20*time.Second)
		defer syncCancel()
		if syncErr := svc.GetCashbackFile(syncCtx); syncErr != nil {
			log.Printf("warn: initial ML -> Postgres sync skipped: %v", syncErr)
		} else {
			log.Println("Initial ML submission synced to Postgres")
		}
	}()

	frontendPath := resolveFrontendIndex(cfg.FrontendIndex)
	r := mux.NewRouter()
	handlers.RegisterRoutes(r, svc, frontendPath)

	server := &http.Server{
		Addr:              ":" + cfg.Port,
		Handler:           r,
		ReadHeaderTimeout: 10 * time.Second,
		WriteTimeout:      90 * time.Second,
	}

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt, syscall.SIGTERM)

	go func() {
		log.Printf("Go backend listening on :%s (ML_SERVICE_URL=%s, frontend=%s)", cfg.Port, mlClient.BaseURL, frontendPath)
		if err := server.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Fatalf("HTTP server error: %v", err)
		}
	}()

	<-stop
	log.Println("Получен сигнал завершения, останавливаемся...")
	cancel()

	shutdownCtx, shutdownCancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer shutdownCancel()
	if err := server.Shutdown(shutdownCtx); err != nil {
		log.Fatalf("Ошибка при плавном закрытии сервера: %v", err)
	}
	log.Println("Приложение успешно остановлено")
}
