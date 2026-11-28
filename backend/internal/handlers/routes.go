package handlers

import (
	"net/http"

	"cashback/internal/usecases"
	"github.com/gorilla/mux"
)

func RegisterRoutes(r *mux.Router, svc *usecases.Cashback, frontendIndex string) {
	h := &Handler{
		svc:           svc,
		frontendIndex: frontendIndex,
	}

	r.Use(corsMiddleware)

	r.HandleFunc("/", h.serveDashboard).Methods(http.MethodGet, http.MethodOptions)
	r.HandleFunc("/favicon.ico", h.favicon).Methods(http.MethodGet)
	r.HandleFunc("/health", h.health).Methods(http.MethodGet, http.MethodOptions)

	api := r.PathPrefix("/api/v1").Subrouter()
	api.HandleFunc("/summary", h.getSummary).Methods(http.MethodGet, http.MethodOptions)
	api.HandleFunc("/analytics", h.getAnalytics).Methods(http.MethodGet, http.MethodOptions)
	api.HandleFunc("/users", h.getUsers).Methods(http.MethodGet, http.MethodOptions)
	api.HandleFunc("/optimize", h.postOptimize).Methods(http.MethodPost, http.MethodOptions)
	api.HandleFunc("/submission", h.getSubmission).Methods(http.MethodGet, http.MethodOptions)
	api.HandleFunc("/retrain", h.postRetrain).Methods(http.MethodPost, http.MethodOptions)
	api.HandleFunc("/rate-curve", h.getRateCurve).Methods(http.MethodGet, http.MethodOptions)
	api.HandleFunc("/models", h.getModels).Methods(http.MethodGet, http.MethodOptions)
	api.HandleFunc("/sync-db", h.postSyncDB).Methods(http.MethodPost, http.MethodOptions)
}
