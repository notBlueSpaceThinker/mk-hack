package config

import (
	"os"
	"strconv"
	"strings"

	"github.com/joho/godotenv"
)

type PostgresConfig struct {
	Host     string
	Port     int
	User     string
	Password string
	DB       string
}

type Config struct {
	Port          string
	MLServiceURL  string
	FrontendIndex string
	Postgres      PostgresConfig
}

func getEnv(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func getEnvInt(key string, fallback int) int {
	v := strings.TrimSpace(os.Getenv(key))
	if v == "" {
		return fallback
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return fallback
	}
	return n
}

// New loads optional .env files and parses environment configuration with safe defaults.
func New() (*Config, error) {
	_ = godotenv.Load()
	_ = godotenv.Load("backend/.env")

	cfg := &Config{
		Port:          getEnv("PORT", "8080"),
		MLServiceURL:  getEnv("ML_SERVICE_URL", "http://localhost:8000"),
		FrontendIndex: strings.TrimSpace(os.Getenv("FRONTEND_INDEX")),
		Postgres: PostgresConfig{
			Host:     getEnv("POSTGRES_HOST", "postgres"),
			Port:     getEnvInt("POSTGRES_PORT", 5432),
			User:     getEnv("POSTGRES_USER", "admin"),
			Password: getEnv("POSTGRES_PASSWORD", "secret_pass"),
			DB:       getEnv("POSTGRES_DB", "cashback"),
		},
	}
	return cfg, nil
}
