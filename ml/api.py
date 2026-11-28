"""FastAPI inference & MILP what-if optimization service for cashback portfolio."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from ml.optimizer.milp_optimizer import optimize_portfolio_milp
from ml.pipeline import run_pipeline

DATA_DIR = Path(os.getenv("ML_DATA_DIR", "data"))
ARTIFACTS_DIR = Path(os.getenv("ML_ARTIFACTS_DIR", "artifacts"))
FRONTEND_INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"

app = FastAPI(
    title="Cashback Uplift & MILP Optimizer API",
    version="1.0.0",
    description="ML inference, behavioral segmentation summary, and interactive MILP portfolio optimization.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class _ArtifactCache:
    q4_scored_df: Optional[pd.DataFrame] = None
    user_segments_df: Optional[pd.DataFrame] = None
    categories_df: Optional[pd.DataFrame] = None
    users_meta_df: Optional[pd.DataFrame] = None
    monthly_history: Optional[List[Dict[str, Any]]] = None
    dashboard_data: Optional[Dict[str, Any]] = None

    def clear(self) -> None:
        self.q4_scored_df = None
        self.user_segments_df = None
        self.categories_df = None
        self.users_meta_df = None
        self.monthly_history = None
        self.dashboard_data = None


_cache = _ArtifactCache()


CANONICAL_SEGMENTS: Dict[int, str] = {
    0: "Топливо и локальные покупки",
    1: "Рестораны и питание вне дома",
    2: "Повседневное потребление",
    3: "Дорожная мобильность",
    4: "Разнообразное потребление",
}


def _normalize_segment_name(name: Optional[str], seg_id: int) -> str:
    raw = str(name or "").strip()
    if not raw or any(w in raw for w in ("Транжира", "Прижимистый", "Сбалансированный")):
        return CANONICAL_SEGMENTS.get(int(seg_id), f"Сегмент {int(seg_id) + 1}")
    return raw


class OptimizeRequest(BaseModel):
    budget_share: float = Field(0.0025, gt=0.0, le=0.1)
    lambda_weight: float = Field(0.3, ge=0.0, le=1.0)
    uplift_scale: float = Field(1.0, gt=0.0, le=5.0)
    max_cats_per_seg: int = Field(3, ge=1, le=20)


class RetrainRequest(BaseModel):
    data_dir: Optional[str] = None
    out_dir: Optional[str] = None
    segments_csv: Optional[str] = None
    budget_share: float = Field(0.0025, gt=0.0, le=0.1)
    lambda_weight: float = Field(0.3, ge=0.0, le=1.0)
    n_clusters: int = Field(5, ge=2, le=20)


def _load_dashboard_data() -> Dict[str, Any]:
    if _cache.dashboard_data is not None:
        return _cache.dashboard_data
    dash_path = ARTIFACTS_DIR / "dashboard_data.json"
    if not dash_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Artifacts not found at {dash_path}. Run /api/v1/retrain or python -m ml.pipeline first.",
        )
    data = json.loads(dash_path.read_text(encoding="utf-8"))
    for p in data.get("segment_portraits", []):
        p["segment_name"] = _normalize_segment_name(p.get("segment_name"), int(p.get("segment_id", 0)))
        if p.get("spending_tier") == "Транжира":
            p["spending_tier"] = "Высокая активность"
        elif p.get("spending_tier") == "Прижимистый":
            p["spending_tier"] = "Умеренная активность"
        elif p.get("spending_tier") == "Сбалансированный":
            p["spending_tier"] = "Базовая активность"
    for o in data.get("selected_offers", []):
        o["segment_name"] = _normalize_segment_name(o.get("segment_name"), int(o.get("segment_id", 0)))
    _cache.dashboard_data = data
    return data


def _load_milp_inputs() -> tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    if _cache.q4_scored_df is None:
        scored_path = ARTIFACTS_DIR / "q4_uplift_scored.parquet"
        if not scored_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Scored uplift dataset missing at {scored_path}. Run pipeline first.",
            )
        _cache.q4_scored_df = pd.read_parquet(scored_path)

    if _cache.user_segments_df is None:
        seg_path = ARTIFACTS_DIR / "user_segments.csv"
        if not seg_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"User segments missing at {seg_path}. Run pipeline first.",
            )
        seg_df = pd.read_csv(seg_path)
        if "segment_name" in seg_df.columns:
            seg_df["segment_name"] = [
                _normalize_segment_name(nm, sid)
                for nm, sid in zip(seg_df["segment_name"], seg_df["segment_id"])
            ]
        _cache.user_segments_df = seg_df

    if _cache.categories_df is None:
        cat_path = DATA_DIR / "categories.csv"
        if cat_path.exists():
            _cache.categories_df = pd.read_csv(cat_path, sep=";")

    return _cache.q4_scored_df, _cache.user_segments_df, _cache.categories_df


def _load_users_meta() -> pd.DataFrame:
    if _cache.users_meta_df is not None:
        return _cache.users_meta_df
    users_path = DATA_DIR / "users.csv"
    if not users_path.exists():
        _cache.users_meta_df = pd.DataFrame(columns=["user_id", "segment", "region", "income_rub_year"])
        return _cache.users_meta_df
    cols = ["user_id", "segment", "region", "income_rub_year"]
    _cache.users_meta_df = pd.read_csv(users_path, sep=";", usecols=cols)
    return _cache.users_meta_df


def _load_monthly_history() -> List[Dict[str, Any]]:
    if _cache.monthly_history is not None:
        return _cache.monthly_history
    hist_path = ARTIFACTS_DIR / "monthly_history.json"
    if hist_path.exists():
        _cache.monthly_history = json.loads(hist_path.read_text(encoding="utf-8"))
        return _cache.monthly_history

    tx_path = DATA_DIR / "transactions.csv"
    _, _, categories_df = _load_milp_inputs()
    if not tx_path.exists() or categories_df is None:
        _cache.monthly_history = []
        return _cache.monthly_history

    el_ids = set(categories_df.loc[categories_df["eligible"] == 1, "category_id"].astype(int))
    tx = pd.read_csv(
        tx_path,
        sep=";",
        usecols=["ts", "amount_rub", "category_id"],
        dtype={"ts": "string", "amount_rub": "float64", "category_id": "int32"},
    )
    tx = tx[(tx["amount_rub"] > 0) & (tx["category_id"].isin(el_ids))].copy()
    tx["month"] = tx["ts"].str.slice(0, 7)
    tx = tx[tx["month"] <= "2025-09"]
    agg = tx.groupby("month", as_index=False)["amount_rub"].sum().sort_values("month")
    history = [
        {"month": str(r.month), "spend_organic": round(float(r.amount_rub), 2)}
        for r in agg.itertuples(index=False)
    ]
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    _cache.monthly_history = history
    return history

    return _cache.q4_scored_df, _cache.user_segments_df, _cache.categories_df


@app.get("/health")
def health() -> Dict[str, Any]:
    ready = (
        (ARTIFACTS_DIR / "dashboard_data.json").exists()
        and (ARTIFACTS_DIR / "q4_uplift_scored.parquet").exists()
        and (ARTIFACTS_DIR / "submission.csv").exists()
    )
    return {
        "status": "ok",
        "artifacts_ready": bool(ready),
        "artifacts_dir": str(ARTIFACTS_DIR),
    }


@app.get("/api/v1/summary")
def get_summary() -> Dict[str, Any]:
    return _load_dashboard_data()


@app.post("/api/v1/optimize")
def post_optimize(req: OptimizeRequest) -> Dict[str, Any]:
    q4_scored_df, user_segments_df, categories_df = _load_milp_inputs()
    selected_df, summary, submission_df = optimize_portfolio_milp(
        q4_scored_df=q4_scored_df,
        user_segments_df=user_segments_df,
        categories_df=categories_df,
        budget_share=req.budget_share,
        lambda_weight=req.lambda_weight,
        uplift_scale=req.uplift_scale,
        max_cats_per_seg=req.max_cats_per_seg,
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    submission_df.to_csv(ARTIFACTS_DIR / "submission.csv", sep=";", index=False)

    portraits: List[Dict[str, Any]] = []
    portraits_path = ARTIFACTS_DIR / "segment_portraits.json"
    if portraits_path.exists():
        portraits = json.loads(portraits_path.read_text(encoding="utf-8"))

    existing_validation: Dict[str, Any] = {}
    dash_path = ARTIFACTS_DIR / "dashboard_data.json"
    if dash_path.exists():
        existing_dash = json.loads(dash_path.read_text(encoding="utf-8"))
        existing_validation = existing_dash.get("validation", {})
        if not portraits:
            portraits = existing_dash.get("segment_portraits", [])

    updated_dash = {
        "summary": summary,
        "segment_portraits": portraits,
        "selected_offers": selected_df.to_dict(orient="records"),
        "validation": existing_validation,
    }
    dash_path.write_text(
        json.dumps(updated_dash, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _cache.dashboard_data = updated_dash
    return updated_dash


@app.get("/api/v1/submission")
def get_submission() -> FileResponse:
    sub_path = ARTIFACTS_DIR / "submission.csv"
    if not sub_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Submission file not found at {sub_path}. Run optimize or retrain first.",
        )
    return FileResponse(
        path=str(sub_path),
        media_type="text/csv; charset=utf-8",
        filename="submission.csv",
    )


@app.post("/api/v1/retrain")
def post_retrain(req: Optional[RetrainRequest] = None) -> Dict[str, Any]:
    cfg = req or RetrainRequest()
    target_data = Path(cfg.data_dir) if cfg.data_dir else DATA_DIR
    target_out = Path(cfg.out_dir) if cfg.out_dir else ARTIFACTS_DIR

    result = run_pipeline(
        data_dir=target_data,
        out_dir=target_out,
        segments_csv=cfg.segments_csv,
        budget_share=cfg.budget_share,
        lambda_weight=cfg.lambda_weight,
        n_clusters=cfg.n_clusters,
    )
    _cache.clear()
    return {
        "status": "retrained",
        "summary": result.get("summary", {}),
        "validation": result.get("validation", {}),
    }


@app.get("/", include_in_schema=False)
def root_dashboard() -> FileResponse:
    if not FRONTEND_INDEX.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Dashboard UI not found at {FRONTEND_INDEX}",
        )
    return FileResponse(
        path=str(FRONTEND_INDEX),
        media_type="text/html; charset=utf-8",
    )


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/v1/rate-curve")
def get_rate_curve(
    lambda_weight: float = Query(0.3, ge=0.0, le=1.0),
    uplift_scale: float = Query(1.0, gt=0.0, le=5.0),
    segment_id: Optional[int] = Query(None),
) -> List[Dict[str, Any]]:
    q4_scored_df, user_segments_df, _ = _load_milp_inputs()
    df = q4_scored_df
    if segment_id is not None:
        seg_users = user_segments_df.loc[
            user_segments_df["segment_id"] == int(segment_id), "user_id"
        ]
        df = df[df["user_id"].isin(seg_users)]

    if df.empty:
        return []

    rate_frac = df["rate_pct"].to_numpy(dtype=float) / 100.0
    s0_q4 = df["s0_q4"].to_numpy(dtype=float)
    m_c = df["m_c"].to_numpy(dtype=float)
    eff_ds = df["deltaS_q4"].to_numpy(dtype=float) * float(uplift_scale)
    eff_spend = np.maximum(s0_q4 + eff_ds, 0.0)
    eff_cb = rate_frac * eff_spend
    eff_score = m_c * eff_ds - (1.0 - float(lambda_weight)) * eff_cb

    tmp = pd.DataFrame({
        "rate_pct": df["rate_pct"].astype(int).to_numpy(),
        "eff_deltaS": eff_ds,
        "eff_cashback": eff_cb,
        "eff_score": eff_score,
        "is_profitable": (eff_score > 0.0).astype(float),
    })

    agg = (
        tmp.groupby("rate_pct", as_index=False)
        .agg(
            n_pairs=("eff_score", "count"),
            sum_deltaS=("eff_deltaS", "sum"),
            sum_cashback=("eff_cashback", "sum"),
            sum_score=("eff_score", "sum"),
            mean_deltaS=("eff_deltaS", "mean"),
            mean_score=("eff_score", "mean"),
            profitable_share=("is_profitable", "mean"),
        )
        .sort_values("rate_pct")
    )

    out: List[Dict[str, Any]] = []
    for row in agg.itertuples(index=False):
        out.append({
            "rate_pct": int(row.rate_pct),
            "n_pairs": int(row.n_pairs),
            "sum_deltaS": round(float(row.sum_deltaS), 2),
            "sum_cashback": round(float(row.sum_cashback), 2),
            "sum_score": round(float(row.sum_score), 2),
            "mean_deltaS": round(float(row.mean_deltaS), 2),
            "mean_score": round(float(row.mean_score), 2),
            "profitable_share_pct": round(float(row.profitable_share) * 100.0, 2),
        })
    return out


@app.get("/api/v1/models")
def get_models() -> Dict[str, Any]:
    artifact_files = [
        "spend_model.joblib",
        "uplift_model.joblib",
        "q4_uplift_scored.parquet",
        "user_segments.csv",
        "submission.csv",
        "dashboard_data.json",
    ]
    artifacts: List[Dict[str, Any]] = []
    for fname in artifact_files:
        fpath = ARTIFACTS_DIR / fname
        if fpath.exists():
            stat = fpath.stat()
            updated = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M")
            artifacts.append({
                "file": fname,
                "exists": True,
                "size_mb": round(stat.st_size / (1024.0 * 1024.0), 2),
                "updated_at": updated,
            })
        else:
            artifacts.append({
                "file": fname,
                "exists": False,
                "size_mb": 0.0,
                "updated_at": "—",
            })

    return {
        "stages": [
            {
                "name": "1. Сегментация (KMeans)",
                "description": "Кластеризация клиентов по органике 2024 года (spend-to-income, доли групп A..F, карта/приложение) на 6 поведенческих портретов.",
            },
            {
                "name": "2. База S0 (HybridSpendPipeline)",
                "description": "Ridge (тренд и сезонность в log1p) + CatBoost (остатки с L2-калибровкой в рублях) → авторегрессия на Q4 2025.",
            },
            {
                "name": "3. Отклик ΔS (HybridUpliftPipeline)",
                "description": "Ridge + монотонная модель CatBoost (monotone_constraints по rate_pct=1) на исторических акциях 2025 года.",
            },
            {
                "name": "4. Портфель (HiGHS MILP)",
                "description": "Линейное целочисленное программирование: <= 3 категорий на сегмент, 1 ставка на пару, строгий лимит бюджета 2024.",
            },
        ],
        "artifacts": artifacts,
    }


@app.get("/api/v1/analytics")
def get_analytics() -> Dict[str, Any]:
    dash = _load_dashboard_data()
    q4_scored_df, user_segments_df, categories_df = _load_milp_inputs()
    history = _load_monthly_history()

    # Seasonal weights for Oct/Nov/Dec from 2024 history scaled by 2025/2024 organic trend
    hist_map = {pt["month"]: float(pt["spend_organic"]) for pt in history}
    q4_24 = [hist_map.get("2024-10", 0.0), hist_map.get("2024-11", 0.0), hist_map.get("2024-12", 0.0)]
    q4_24_sum = sum(q4_24)
    weights = [v / q4_24_sum for v in q4_24] if q4_24_sum > 0 else [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]

    sum_24_9m = sum(hist_map.get(f"2024-{m:02d}", 0.0) for m in range(1, 10))
    sum_25_9m = sum(hist_map.get(f"2025-{m:02d}", 0.0) for m in range(1, 10))
    trend_ratio = (sum_25_9m / sum_24_9m) if sum_24_9m > 0 else 1.0

    if q4_24_sum > 0:
        total_q4_organic = q4_24_sum * trend_ratio
    else:
        base_pairs = q4_scored_df[["user_id", "category_id", "s0_q4"]].drop_duplicates(["user_id", "category_id"])
        total_q4_organic = float(base_pairs["s0_q4"].clip(lower=0.0).sum())
    total_delta_s = float(dash.get("summary", {}).get("total_deltaS", 0.0))

    timeline: List[Dict[str, Any]] = [
        {
            "month": pt["month"],
            "is_forecast": False,
            "spend_organic": round(float(pt["spend_organic"]), 2),
            "spend_with_cashback": round(float(pt["spend_organic"]), 2),
            "uplift": 0.0,
        }
        for pt in history
    ]
    for ym, w in zip(("2025-10", "2025-11", "2025-12"), weights):
        s_org = total_q4_organic * w
        up = total_delta_s * w
        timeline.append({
            "month": ym,
            "is_forecast": True,
            "spend_organic": round(s_org, 2),
            "spend_with_cashback": round(s_org + up, 2),
            "uplift": round(up, 2),
        })

    # Top categories pie chart aggregated from MILP selected_offers
    selected_offers = dash.get("selected_offers", [])
    cat_agg: Dict[int, Dict[str, Any]] = {}
    for o in selected_offers:
        cid = int(o["category_id"])
        if cid not in cat_agg:
            cat_agg[cid] = {
                "category_id": cid,
                "category_name": str(o.get("category_name") or cid),
                "score": 0.0,
                "deltaS": 0.0,
                "cashback": 0.0,
                "n_users": 0,
            }
        cat_agg[cid]["score"] += float(o.get("seg_score", 0.0))
        cat_agg[cid]["deltaS"] += float(o.get("seg_deltaS", 0.0))
        cat_agg[cid]["cashback"] += float(o.get("seg_cashback", 0.0))
        cat_agg[cid]["n_users"] += int(o.get("seg_n_users", 0))

    pie_rows = sorted(cat_agg.values(), key=lambda x: x["score"], reverse=True)
    sum_pos_score = sum(max(0.0, x["score"]) for x in pie_rows) or 1.0
    sum_pos_ds = sum(max(0.0, x["deltaS"]) for x in pie_rows) or 1.0
    for row in pie_rows:
        row["score"] = round(row["score"], 2)
        row["deltaS"] = round(row["deltaS"], 2)
        row["cashback"] = round(row["cashback"], 2)
        row["share_score_pct"] = round(100.0 * max(0.0, row["score"]) / sum_pos_score, 1)
        row["share_deltaS_pct"] = round(100.0 * max(0.0, row["deltaS"]) / sum_pos_ds, 1)

    segments_list = [
        {
            "segment_id": int(p["segment_id"]),
            "segment_name": _normalize_segment_name(p.get("segment_name"), int(p["segment_id"])),
            "n_users": int(p.get("n_users", 0)),
        }
        for p in dash.get("segment_portraits", [])
    ]
    categories_list = [
        {"category_id": row["category_id"], "category_name": row["category_name"]}
        for row in pie_rows
    ]
    if not categories_list and categories_df is not None:
        el = categories_df[categories_df["eligible"] == 1]
        categories_list = [
            {"category_id": int(r.category_id), "category_name": str(r.name)}
            for r in el.itertuples(index=False)
        ]

    return {
        "timeline": timeline,
        "q4_totals": {
            "spend_organic": round(total_q4_organic, 2),
            "spend_with_cashback": round(total_q4_organic + total_delta_s, 2),
            "uplift": round(total_delta_s, 2),
            "uplift_pct": round((100.0 * total_delta_s / total_q4_organic) if total_q4_organic > 0 else 0.0, 2),
        },
        "categories_pie": pie_rows,
        "segments": segments_list,
        "categories": categories_list,
    }


@app.get("/api/v1/users")
def get_users(
    segment_id: Optional[int] = Query(None),
    category_id: Optional[int] = Query(None),
    bank_segment: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    sort_by: str = Query("score", pattern="^(score|deltaS|spend)$"),
    limit: int = Query(50, ge=1, le=200),
) -> Dict[str, Any]:
    dash = _load_dashboard_data()
    q4_scored_df, user_segments_df, categories_df = _load_milp_inputs()
    users_meta_df = _load_users_meta()

    sub_path = ARTIFACTS_DIR / "submission.csv"
    if not sub_path.exists():
        return {"total_matched": 0, "total_users": 0, "items": []}

    sub_df = pd.read_csv(sub_path, sep=";")
    if sub_df.empty:
        return {"total_matched": 0, "total_users": 0, "items": []}

    merged = sub_df.merge(
        q4_scored_df[["user_id", "category_id", "rate_pct", "m_c", "s0_q4", "deltaS_q4"]],
        on=["user_id", "category_id", "rate_pct"],
        how="inner",
    )

    summary = dash.get("summary", {})
    lam = float(summary.get("lambda_weight", 0.3))
    up_scale = float(summary.get("uplift_scale", 1.0))

    merged["eff_deltaS"] = merged["deltaS_q4"].astype(float) * up_scale
    merged["eff_spend"] = np.maximum(merged["s0_q4"].astype(float) + merged["eff_deltaS"], 0.0)
    merged["eff_cashback"] = (merged["rate_pct"].astype(float) / 100.0) * merged["eff_spend"]
    merged["eff_score"] = (
        merged["m_c"].astype(float) * merged["eff_deltaS"]
        - (1.0 - lam) * merged["eff_cashback"]
    )

    if categories_df is not None and "name" in categories_df.columns:
        cat_map = categories_df[["category_id", "name"]].rename(columns={"name": "category_name"})
        merged = merged.merge(cat_map, on="category_id", how="left")
    else:
        merged["category_name"] = merged["category_id"].astype(str)
    merged["category_name"] = merged["category_name"].fillna(merged["category_id"].astype(str))

    seg_cols = [c for c in ("user_id", "segment_id", "segment_name") if c in user_segments_df.columns]
    merged = merged.merge(user_segments_df[seg_cols].drop_duplicates("user_id"), on="user_id", how="left")
    merged["segment_id"] = merged["segment_id"].fillna(0).astype(int)
    if "segment_name" not in merged.columns:
        merged["segment_name"] = merged["segment_id"].map(lambda s: _normalize_segment_name("", int(s)))
    else:
        merged["segment_name"] = [
            _normalize_segment_name(nm, sid)
            for nm, sid in zip(merged["segment_name"].fillna(""), merged["segment_id"])
        ]

    if not users_meta_df.empty:
        merged = merged.merge(
            users_meta_df[["user_id", "segment", "region"]].drop_duplicates("user_id"),
            on="user_id",
            how="left",
        ).rename(columns={"segment": "bank_segment"})
    else:
        merged["bank_segment"] = "mass"
        merged["region"] = "—"
    merged["bank_segment"] = merged["bank_segment"].fillna("mass").astype(str)
    merged["region"] = merged["region"].fillna("—").astype(str)

    total_users = int(merged["user_id"].nunique())

    if segment_id is not None:
        merged = merged[merged["segment_id"] == int(segment_id)]
    if category_id is not None:
        merged = merged[merged["category_id"] == int(category_id)]
    if bank_segment is not None and bank_segment.strip():
        merged = merged[merged["bank_segment"] == bank_segment.strip()]

    if merged.empty:
        return {"total_matched": 0, "total_users": total_users, "items": []}

    user_agg = (
        merged.groupby(
            ["user_id", "segment_id", "segment_name", "bank_segment", "region"],
            as_index=False,
            dropna=False,
        )
        .agg(
            s0_q4=("s0_q4", "sum"),
            pred_spend_q4=("eff_spend", "sum"),
            deltaS_q4=("eff_deltaS", "sum"),
            cashback_q4=("eff_cashback", "sum"),
            score_q4=("eff_score", "sum"),
        )
    )

    offers_by_user: Dict[int, List[Dict[str, Any]]] = {}
    for row in merged.sort_values(["user_id", "eff_score"], ascending=[True, False]).itertuples(index=False):
        uid = int(row.user_id)
        offers_by_user.setdefault(uid, []).append({
            "category_id": int(row.category_id),
            "category_name": str(row.category_name),
            "rate_pct": int(row.rate_pct),
        })

    if search and search.strip():
        q = search.strip().lower()
        def _matches(r) -> bool:
            uid = int(r.user_id)
            if q in str(uid) or q in str(r.region).lower() or q in str(r.segment_name).lower():
                return True
            return any(q in off["category_name"].lower() for off in offers_by_user.get(uid, []))
        mask = [_matches(r) for r in user_agg.itertuples(index=False)]
        user_agg = user_agg.loc[mask]

    sort_col = {"score": "score_q4", "deltaS": "deltaS_q4", "spend": "pred_spend_q4"}[sort_by]
    user_agg = user_agg.sort_values(sort_col, ascending=False)
    total_matched = int(len(user_agg))
    top_df = user_agg.head(int(limit))

    items: List[Dict[str, Any]] = []
    for r in top_df.itertuples(index=False):
        uid = int(r.user_id)
        items.append({
            "user_id": uid,
            "segment_id": int(r.segment_id),
            "segment_name": str(r.segment_name),
            "bank_segment": str(r.bank_segment),
            "region": str(r.region),
            "s0_q4": round(float(r.s0_q4), 2),
            "pred_spend_q4": round(float(r.pred_spend_q4), 2),
            "deltaS_q4": round(float(r.deltaS_q4), 2),
            "cashback_q4": round(float(r.cashback_q4), 2),
            "score_q4": round(float(r.score_q4), 2),
            "offers": offers_by_user.get(uid, []),
        })

    return {
        "total_matched": total_matched,
        "total_users": total_users,
        "items": items,
    }
