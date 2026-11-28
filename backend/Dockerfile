FROM golang:1.26-alpine AS build

WORKDIR /app

COPY go.mod go.sum ./
RUN go mod download

COPY . .
RUN CGO_ENABLED=0 go build -o /cashback ./cmd

FROM alpine:3.20

WORKDIR /app

RUN apk add --no-cache ca-certificates

COPY --from=build /cashback /app/cashback
COPY --from=build /app/migrations /app/migrations
COPY --from=build /app/.env /app/.env

EXPOSE 8080

CMD ["/app/cashback"]