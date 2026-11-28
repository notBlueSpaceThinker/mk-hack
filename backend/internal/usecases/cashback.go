package usecases

import (
	"bytes"
	"context"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"strconv"
	"time"

	integrations "cashback/internal/Integrations"
	"cashback/internal/validator"
)

type MLIntegration interface {
	GetFile(ctx context.Context) ([]byte, error)
	Health(ctx context.Context) (*integrations.HealthResponse, error)
	GetSummary(ctx context.Context) (*integrations.DashboardData, error)
	Optimize(ctx context.Context, req integrations.OptimizeRequest) (*integrations.DashboardData, error)
	Retrain(ctx context.Context, req *integrations.RetrainRequest) (*integrations.RetrainResponse, error)
	FetchSubmissionCSV(ctx context.Context) ([]byte, error)
	GetAnalytics(ctx context.Context) (json.RawMessage, error)
	GetUsers(ctx context.Context, rawQuery string) (json.RawMessage, error)
	GetRateCurve(ctx context.Context, rawQuery string) (json.RawMessage, error)
	GetModels(ctx context.Context) (json.RawMessage, error)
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

var ErrNoRowsInFile = errors.New("no rows in submission file")

func (o *Cashback) GetCashbackFile(ctx context.Context) error {
	fileBytes, err := o.MLIntegration.GetFile(ctx)
	if err != nil {
		return fmt.Errorf("receive submission CSV from ML: %w", err)
	}

	reader := csv.NewReader(bytes.NewReader(fileBytes))
	reader.Comma = ';'

	if _, err := reader.Read(); err != nil {
		if err == io.EOF {
			return ErrNoRowsInFile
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
		if len(record) < 3 {
			continue
		}
		rate, err := strconv.ParseFloat(record[2], 64)
		if err != nil {
			return fmt.Errorf("parse rate_pct %q: %w", record[2], err)
		}
		rows = append(rows, []any{
			record[0],
			record[1],
			rate,
		})
	}

	if len(rows) == 0 {
		return ErrNoRowsInFile
	}

	if err := o.Repo.SaveCashbackCSV(ctx, rows); err != nil {
		return fmt.Errorf("save cashback rows: %w", err)
	}

	return nil
}

func (o *Cashback) Health(ctx context.Context) (*integrations.HealthResponse, error) {
	return o.MLIntegration.Health(ctx)
}

func (o *Cashback) GetSummary(ctx context.Context) (*integrations.DashboardData, error) {
	return o.MLIntegration.GetSummary(ctx)
}

func (o *Cashback) Optimize(ctx context.Context, req integrations.OptimizeRequest) (*integrations.DashboardData, error) {
	data, err := o.MLIntegration.Optimize(ctx, req)
	if err != nil {
		return nil, err
	}
	go func() {
		syncCtx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()
		if syncErr := o.GetCashbackFile(syncCtx); syncErr != nil {
			log.Printf("warn: sync submission to postgres after optimize: %v", syncErr)
		}
	}()
	return data, nil
}

func (o *Cashback) Retrain(ctx context.Context, req *integrations.RetrainRequest) (*integrations.RetrainResponse, error) {
	resp, err := o.MLIntegration.Retrain(ctx, req)
	if err != nil {
		return nil, err
	}
	go func() {
		syncCtx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()
		if syncErr := o.GetCashbackFile(syncCtx); syncErr != nil {
			log.Printf("warn: sync submission to postgres after retrain: %v", syncErr)
		}
	}()
	return resp, nil
}

func (o *Cashback) FetchSubmissionCSV(ctx context.Context) ([]byte, error) {
	return o.MLIntegration.FetchSubmissionCSV(ctx)
}

func (o *Cashback) GetAnalytics(ctx context.Context) (json.RawMessage, error) {
	return o.MLIntegration.GetAnalytics(ctx)
}

func (o *Cashback) GetUsers(ctx context.Context, rawQuery string) (json.RawMessage, error) {
	return o.MLIntegration.GetUsers(ctx, rawQuery)
}

func (o *Cashback) GetRateCurve(ctx context.Context, rawQuery string) (json.RawMessage, error) {
	return o.MLIntegration.GetRateCurve(ctx, rawQuery)
}

func (o *Cashback) GetModels(ctx context.Context) (json.RawMessage, error) {
	return o.MLIntegration.GetModels(ctx)
}
