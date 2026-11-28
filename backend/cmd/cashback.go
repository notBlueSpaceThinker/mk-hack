package main

import (
	"cashback/env"
	"cashback/internal/handlers"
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

	"github.com/gorilla/mux"
	_ "github.com/jackc/pgx/v5/stdlib"
	"github.com/pressly/goose/v3"
)

func main() {
	print("Im here")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	cfg, err := env.New()
	if err != nil {
		log.Fatalf("cannot parse env: %v", err)
	}

	postgresHost := cfg.Postgres.Host
	if postgresHost == "" {
		postgresHost = "postgres"
	}
	dsn := fmt.Sprintf("postgres://%s:%s@%s:%d/%s",
		cfg.Postgres.User, cfg.Postgres.Password, postgresHost, cfg.Postgres.Port, cfg.Postgres.DB)

	db, err := sql.Open("pgx", dsn)
	if err != nil {
		log.Fatalf("Ошибка подключения к БД test: %v", err)
		return
	}
	defer db.Close()

	if err := db.PingContext(ctx); err != nil {
		log.Fatalf("БД недоступна: %v", err)
	}

	// Применяем миграции
	if err := goose.SetDialect("postgres"); err != nil {
		log.Fatalf("Ошибка установки диалекта goose: %v", err)
	}

	migrationsPath := "migrations"
	if err := goose.Up(db, migrationsPath); err != nil {
		log.Fatalf("Ошибка выполнения миграций: %v", err)
	}

	r := mux.NewRouter()
	handlers.RegisterRoutes(r)
	
	server := &http.Server{
		Addr:         ":8080",
		Handler:      r,
		ReadTimeout:  15 * time.Second,
		WriteTimeout: 15 * time.Second,
	}

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt, syscall.SIGTERM)

	go func() {
		log.Println("Сервер запущен на порту :8080")
		if err := server.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Fatalf("Ошибка сервера: %v", err)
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
