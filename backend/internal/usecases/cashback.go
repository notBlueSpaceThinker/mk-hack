package services

import (
	"cashback/internal/validator"
	"context"
	"errors"
	"fmt"
	"io"
	"encoding/csv"
	"bytes"
)


type MLIntegration interface {
	GetFile(context.Context) ([]byte, error)
}

type Repository interface {
	SaveCashbackCSV(ctx context.Context, rows [][]any) error
}

type Cashback struct {
	MLIntegration MLIntegration `validate:"required"`
	Repo          Repository    `validate:"required"`
}

func New(ml MLIntegration, repo Repository) (*Cashback, error) {
	c := &Cashback{
		MLIntegration: ml,
		Repo:          repo,
	}
	
	if err := validator.Struct(c); err != nil {
		return nil, fmt.Errorf("invalid cashback dependencies: %w", err)
	}

	return c, nil
}

var NoRowsInFileError = errors.New("No rows in file")

func (o *Cashback) GetCashbackFile(ctx context.Context) error {
	fileBytes, err := o.MLIntegration.GetFile(ctx)
	if err != nil {
		return fmt.Errorf("Can't recieve file from ML: %w", err)
	}

	reader := csv.NewReader(bytes.NewReader(fileBytes))
	reader.Comma = ',' // если разделитель точка с запятой, укажите ';'

	// Пропускаем первую строку с заголовками (если она есть в CSV)
	if _, err := reader.Read(); err != nil {
		if err == io.EOF {
			return err
		}
		return fmt.Errorf("read csv header: %w", err)
	}

	var rows [][]any
	for {
		record, err := reader.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return fmt.Errorf("parse csv row: %w", err)
		}

		// Собираем строку в порядке колонок таблицы БД.
		// pgx сам сконвертирует строки в нужные типы Postgres (int, numeric и т.д.)
		rows = append(rows, []any{
			record[0], // например, user_id
			record[1], // например, category
			record[2], // например, percent
		})
	}

	if len(rows) == 0 {
		return NoRowsInFileError
	}

	// 3. Загружаем все строки в Postgres одним быстрым батчем
	if err := o.Repo.SaveCashbackCSV(ctx, rows); err != nil {
		return fmt.Errorf("save cashback rows: %w", err)
	}

	return nil
}