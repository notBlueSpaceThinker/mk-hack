-- +goose Up
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    category_id TEXT,
    rate_pct FLOAT
);

-- +goose Down
DROP TABLE IF EXISTS users;