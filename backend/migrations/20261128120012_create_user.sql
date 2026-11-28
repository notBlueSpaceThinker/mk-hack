-- +goose Up
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT NOT NULL,
    category_id TEXT NOT NULL,
    rate_pct DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (user_id, category_id)
);

-- +goose Down
DROP TABLE IF EXISTS users;
