package main

import (
	"cashback/env"
	"context"

	// "github.com/gorilla/mux"
	"fmt"

	_ "github.com/jackc/pgx/v5/stdlib"

	"log"

	"github.com/pressly/goose/v3"
)

func main() {
	_, cancel := context.WithCancel(context.Background())
	defer cancel()

	env, err := env.New()
	if err != nil {
		log.Fatalf("cannot parse env: %v", err)
	}

	dsn := fmt.Sprintf("postgres://%s:%s@localhost:%s/%s", env.Postgres.User, env.Postgres.Password, env.Postgres.Password, env.Postgres.DB)
	fmt.Println("Строка подключения:", dsn)

	if err := goose.SetDialect("postgres"); err != nil {
		log.Fatalf("Ошибка установки диалекта goose: %v", err)
	}

	// migrationsPath := "/app/migrations"
	// server := &http.Server{
	// 	Addr:    ":8080",
	// 	Handler: r,
	// }

	// stop := make(chan os.Signal, 1)
	// signal.Notify(stop, os.Interrupt, syscall.SIGTERM)

	// go func() {
	// 	log.Println("Сервер запущен на порту :8080")
	// 	if err := server.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
	// 		log.Fatalf("Ошибка сервера: %v", err)
	// 	}
	// }()

	// <-stop
	// log.Println("Получен сигнал завершения, останавливаемся...")

	// cancel()

	// shutdownCtx, shutdownCancel := context.WithTimeout(context.Background(), 5*time.Second)
	// defer shutdownCancel()

	// if err := server.Shutdown(shutdownCtx); err != nil {
	// 	log.Fatalf("Ошибка при плавном закрытии сервера: %v", err)
	// }

	log.Println("Приложение успешно остановлено")
}
