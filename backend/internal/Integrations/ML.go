package integrations

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

const defaultMLServiceURL = "http://localhost:8000"

// MLClient communicates with the Python FastAPI ML inference & MILP service.
// It satisfies services.MLIntegration via GetFile().
type MLClient struct {
	BaseURL           string
	HTTPClient        *http.Client
	SubmissionOutPath string
	LastSubmissionCSV []byte
	LastErr           error
}

type HealthResponse struct {
	Status         string `json:"status"`
	ArtifactsReady bool   `json:"artifacts_ready"`
	ArtifactsDir   string `json:"artifacts_dir"`
}

type OptimizeRequest struct {
	BudgetShare   float64 `json:"budget_share"`
	LambdaWeight  float64 `json:"lambda_weight"`
	UpliftScale   float64 `json:"uplift_scale"`
	MaxCatsPerSeg int     `json:"max_cats_per_seg"`
}

type RetrainRequest struct {
	DataDir      *string `json:"data_dir,omitempty"`
	OutDir       *string `json:"out_dir,omitempty"`
	SegmentsCSV  *string `json:"segments_csv,omitempty"`
	BudgetShare  float64 `json:"budget_share"`
	LambdaWeight float64 `json:"lambda_weight"`
	NClusters    int     `json:"n_clusters"`
}

type SummaryMetrics struct {
	BudgetLimit          float64 `json:"budget_limit"`
	BudgetUsed           float64 `json:"budget_used"`
	BudgetUtilizationPct float64 `json:"budget_utilization_pct"`
	TotalScore           float64 `json:"total_score"`
	TotalDeltaS          float64 `json:"total_deltaS"`
	TotalCashback        float64 `json:"total_cashback"`
	TotalS0Q4            float64 `json:"total_s0_q4"`
	NOffersSegments      int     `json:"n_offers_segments"`
	NUsersCovered        int     `json:"n_users_covered"`
	NSubmissionRows      int     `json:"n_submission_rows"`
	LambdaWeight         float64 `json:"lambda_weight"`
	BudgetShare          float64 `json:"budget_share"`
	UpliftScale          float64 `json:"uplift_scale"`
	MaxCatsPerSeg        int     `json:"max_cats_per_seg"`
	SolverStatus         int     `json:"solver_status"`
	SolverMessage        string  `json:"solver_message"`
}

type SegmentPortrait struct {
	SegmentID            int                `json:"segment_id"`
	SegmentName          string             `json:"segment_name"`
	SpendingTier         string             `json:"spending_tier"`
	TopBizGroup          string             `json:"top_biz_group"`
	TopBizGroupRU        string             `json:"top_biz_group_ru"`
	NUsers               int                `json:"n_users"`
	ShareUsersPct        float64            `json:"share_users_pct"`
	MedianIncomeYear     float64            `json:"median_income_year"`
	MedianSpend2024      float64            `json:"median_spend_2024"`
	MedianSpendToIncome  float64            `json:"median_spend_to_income"`
	DiscretionaryShare   float64            `json:"discretionary_share"`
	IsSalaryPct          float64            `json:"is_salary_pct"`
	UsesAppPct           float64            `json:"uses_app_pct"`
	GroupShares          map[string]float64 `json:"group_shares"`
}

type SelectedOffer struct {
	SegmentID    int     `json:"segment_id"`
	SegmentName  string  `json:"segment_name"`
	CategoryID   int     `json:"category_id"`
	CategoryName string  `json:"category_name"`
	RatePct      int     `json:"rate_pct"`
	SegNUsers    int     `json:"seg_n_users"`
	SegS0Q4      float64 `json:"seg_s0_q4"`
	SegDeltaS    float64 `json:"seg_deltaS"`
	SegCashback  float64 `json:"seg_cashback"`
	SegScore     float64 `json:"seg_score"`
	SegBudget    float64 `json:"seg_budget"`
	AvgMC        float64 `json:"avg_m_c"`
	ROI          float64 `json:"roi"`
}

type ValidationResult struct {
	Checked    bool   `json:"checked"`
	Passed     bool   `json:"passed"`
	ReturnCode int    `json:"returncode"`
	Output     string `json:"output"`
}

type DashboardData struct {
	Summary          SummaryMetrics    `json:"summary"`
	SegmentPortraits []SegmentPortrait `json:"segment_portraits"`
	SelectedOffers   []SelectedOffer   `json:"selected_offers"`
	Validation       ValidationResult  `json:"validation"`
}

type RetrainResponse struct {
	Status     string           `json:"status"`
	Summary    SummaryMetrics   `json:"summary"`
	Validation ValidationResult `json:"validation"`
}

// NewMLClient initializes an MLClient from baseURL or the ML_SERVICE_URL env variable.
func NewMLClient(baseURL string) *MLClient {
	resolved := strings.TrimSpace(baseURL)
	if resolved == "" {
		resolved = strings.TrimSpace(os.Getenv("ML_SERVICE_URL"))
	}
	if resolved == "" {
		resolved = defaultMLServiceURL
	}
	return &MLClient{
		BaseURL: strings.TrimRight(resolved, "/"),
		HTTPClient: &http.Client{
			Timeout: 60 * time.Second,
		},
	}
}

func (c *MLClient) doJSON(ctx context.Context, method, path string, payload any, out any) error {
	var bodyReader io.Reader
	if payload != nil {
		raw, err := json.Marshal(payload)
		if err != nil {
			return fmt.Errorf("marshal %s %s: %w", method, path, err)
		}
		bodyReader = bytes.NewReader(raw)
	}

	req, err := http.NewRequestWithContext(ctx, method, c.BaseURL+path, bodyReader)
	if err != nil {
		return fmt.Errorf("build request %s %s: %w", method, path, err)
	}
	if payload != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	req.Header.Set("Accept", "application/json")

	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return fmt.Errorf("request %s %s: %w", method, path, err)
	}
	defer resp.Body.Close()

	respBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		return fmt.Errorf("read response %s %s: %w", method, path, err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("ml service %s %s returned %d: %s", method, path, resp.StatusCode, strings.TrimSpace(string(respBytes)))
	}

	if out != nil {
		if err := json.Unmarshal(respBytes, out); err != nil {
			return fmt.Errorf("decode response %s %s: %w", method, path, err)
		}
	}
	return nil
}

func (c *MLClient) Health(ctx context.Context) (*HealthResponse, error) {
	var out HealthResponse
	if err := c.doJSON(ctx, http.MethodGet, "/health", nil, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (c *MLClient) GetSummary(ctx context.Context) (*DashboardData, error) {
	var out DashboardData
	if err := c.doJSON(ctx, http.MethodGet, "/api/v1/summary", nil, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (c *MLClient) Optimize(ctx context.Context, req OptimizeRequest) (*DashboardData, error) {
	var out DashboardData
	if err := c.doJSON(ctx, http.MethodPost, "/api/v1/optimize", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (c *MLClient) Retrain(ctx context.Context, req *RetrainRequest) (*RetrainResponse, error) {
	var out RetrainResponse
	if err := c.doJSON(ctx, http.MethodPost, "/api/v1/retrain", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (c *MLClient) FetchSubmissionCSV(ctx context.Context) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.BaseURL+"/api/v1/submission", nil)
	if err != nil {
		return nil, fmt.Errorf("build submission request: %w", err)
	}
	req.Header.Set("Accept", "text/csv")

	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("fetch submission: %w", err)
	}
	defer resp.Body.Close()

	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("read submission body: %w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("ml service GET /api/v1/submission returned %d: %s", resp.StatusCode, strings.TrimSpace(string(data)))
	}
	return data, nil
}

// GetFile satisfies usecases.MLIntegration by fetching the latest submission.csv payload.
func (c *MLClient) GetFile(ctx context.Context) ([]byte, error) {
	data, err := c.FetchSubmissionCSV(ctx)
	c.LastSubmissionCSV = data
	c.LastErr = err
	if err == nil && c.SubmissionOutPath != "" {
		if writeErr := os.WriteFile(c.SubmissionOutPath, data, 0o644); writeErr != nil {
			c.LastErr = writeErr
			return nil, writeErr
		}
	}
	return data, err
}

func (c *MLClient) doRawGET(ctx context.Context, pathWithQuery string) (json.RawMessage, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.BaseURL+pathWithQuery, nil)
	if err != nil {
		return nil, fmt.Errorf("build request GET %s: %w", pathWithQuery, err)
	}
	req.Header.Set("Accept", "application/json")

	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("request GET %s: %w", pathWithQuery, err)
	}
	defer resp.Body.Close()

	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("read response GET %s: %w", pathWithQuery, err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("ml service GET %s returned %d: %s", pathWithQuery, resp.StatusCode, strings.TrimSpace(string(data)))
	}
	return json.RawMessage(data), nil
}

func (c *MLClient) GetAnalytics(ctx context.Context) (json.RawMessage, error) {
	return c.doRawGET(ctx, "/api/v1/analytics")
}

func (c *MLClient) GetUsers(ctx context.Context, rawQuery string) (json.RawMessage, error) {
	path := "/api/v1/users"
	if strings.TrimSpace(rawQuery) != "" {
		path += "?" + rawQuery
	}
	return c.doRawGET(ctx, path)
}

func (c *MLClient) GetRateCurve(ctx context.Context, rawQuery string) (json.RawMessage, error) {
	path := "/api/v1/rate-curve"
	if strings.TrimSpace(rawQuery) != "" {
		path += "?" + rawQuery
	}
	return c.doRawGET(ctx, path)
}

func (c *MLClient) GetModels(ctx context.Context) (json.RawMessage, error) {
	return c.doRawGET(ctx, "/api/v1/models")
}
