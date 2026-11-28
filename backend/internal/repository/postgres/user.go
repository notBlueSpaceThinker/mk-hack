package postgres

import (
	"context"
	"fmt"
	"github.com/jackc/pgx/v5"


	"github.com/jackc/pgx/v5/pgxpool"
)

type UserRepository struct {
	pool *pgxpool.Pool
}

func NewUserRepository(pool *pgxpool.Pool) *UserRepository {
	return &UserRepository{pool: pool}
}

func (r *UserRepository) SaveCashbackCSV(ctx context.Context, rows [][]any) error {
	if len(rows) == 0 {
		return nil
	}

	tableName := pgx.Identifier{"user"}
	columns := []string{"user_id", "category", "percent"} // реальные колонки надо

	tx, err := r.pool.Begin(ctx)
	if err != nil {
		return fmt.Errorf("begin tx: %w", err)
	}
	defer tx.Rollback(ctx) 

	if _, err := tx.Exec(ctx, "TRUNCATE TABLE user"); err != nil {
		return fmt.Errorf("truncate user: %w", err)
	}

	_, err = tx.CopyFrom(
		ctx,
		tableName,
		columns,
		pgx.CopyFromRows(rows),
	)
	if err != nil {
		return fmt.Errorf("copy from rows: %w", err)
	}

	if err := tx.Commit(ctx); err != nil {
		return fmt.Errorf("commit tx: %w", err)
	}

	return nil
}
