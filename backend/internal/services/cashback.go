package services

import (
	"fmt"
	"cashback/internal/validator"
)


type MLIntegration interface {
	GetFile()
}

type Repository interface {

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