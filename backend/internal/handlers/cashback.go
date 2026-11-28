package handlers

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"

	integrations "cashback/internal/Integrations"
	"cashback/internal/usecases"
)

type Handler struct {
	svc           *usecases.Cashback
	frontendIndex string
}

func corsMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Accept")

		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeRawJSON(w http.ResponseWriter, status int, raw json.RawMessage) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_, _ = w.Write(raw)
}

func writeError(w http.ResponseWriter, status int, err error) {
	writeJSON(w, status, map[string]string{"error": err.Error()})
}

func (h *Handler) serveDashboard(w http.ResponseWriter, r *http.Request) {
	if h.frontendIndex == "" {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "frontend index path is not configured"})
		return
	}
	if _, err := os.Stat(h.frontendIndex); err != nil {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "frontend/index.html not found"})
		return
	}
	http.ServeFile(w, r, h.frontendIndex)
}

func (h *Handler) favicon(w http.ResponseWriter, _ *http.Request) {
	w.WriteHeader(http.StatusNoContent)
}

func (h *Handler) health(w http.ResponseWriter, r *http.Request) {
	mlHealth, err := h.svc.Health(r.Context())
	if err != nil {
		writeJSON(w, http.StatusBadGateway, map[string]any{
			"backend":    "go",
			"ml_healthy": false,
			"error":      err.Error(),
		})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"backend":    "go",
		"ml_healthy": true,
		"ml_service": mlHealth,
	})
}

func (h *Handler) getSummary(w http.ResponseWriter, r *http.Request) {
	data, err := h.svc.GetSummary(r.Context())
	if err != nil {
		writeError(w, http.StatusBadGateway, err)
		return
	}
	writeJSON(w, http.StatusOK, data)
}

func (h *Handler) getAnalytics(w http.ResponseWriter, r *http.Request) {
	raw, err := h.svc.GetAnalytics(r.Context())
	if err != nil {
		writeError(w, http.StatusBadGateway, err)
		return
	}
	writeRawJSON(w, http.StatusOK, raw)
}

func (h *Handler) getUsers(w http.ResponseWriter, r *http.Request) {
	raw, err := h.svc.GetUsers(r.Context(), r.URL.RawQuery)
	if err != nil {
		writeError(w, http.StatusBadGateway, err)
		return
	}
	writeRawJSON(w, http.StatusOK, raw)
}

func (h *Handler) postOptimize(w http.ResponseWriter, r *http.Request) {
	var req integrations.OptimizeRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	data, err := h.svc.Optimize(r.Context(), req)
	if err != nil {
		writeError(w, http.StatusBadGateway, err)
		return
	}
	writeJSON(w, http.StatusOK, data)
}

func (h *Handler) getSubmission(w http.ResponseWriter, r *http.Request) {
	csvBytes, err := h.svc.FetchSubmissionCSV(r.Context())
	if err != nil {
		writeError(w, http.StatusBadGateway, err)
		return
	}
	w.Header().Set("Content-Type", "text/csv; charset=utf-8")
	w.Header().Set("Content-Disposition", `attachment; filename="submission.csv"`)
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(csvBytes)
}

func (h *Handler) postRetrain(w http.ResponseWriter, r *http.Request) {
	var req integrations.RetrainRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil && !errors.Is(err, io.EOF) {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	resp, err := h.svc.Retrain(r.Context(), &req)
	if err != nil {
		writeError(w, http.StatusBadGateway, err)
		return
	}
	writeJSON(w, http.StatusOK, resp)
}

func (h *Handler) getRateCurve(w http.ResponseWriter, r *http.Request) {
	raw, err := h.svc.GetRateCurve(r.Context(), r.URL.RawQuery)
	if err != nil {
		writeError(w, http.StatusBadGateway, err)
		return
	}
	writeRawJSON(w, http.StatusOK, raw)
}

func (h *Handler) getModels(w http.ResponseWriter, r *http.Request) {
	raw, err := h.svc.GetModels(r.Context())
	if err != nil {
		writeError(w, http.StatusBadGateway, err)
		return
	}
	writeRawJSON(w, http.StatusOK, raw)
}

func (h *Handler) postSyncDB(w http.ResponseWriter, r *http.Request) {
	if err := h.svc.GetCashbackFile(r.Context()); err != nil {
		writeError(w, http.StatusBadGateway, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "synced"})
}
