package validator

import "github.com/go-playground/validator/v10"


var Validator = validator.New()

func Struct(s any) error {
	return Validator.Struct(s)
}
