"""End-to-end cashback ML pipeline: preprocessing, segmentation, S0, uplift, and MILP."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from ml.model.model import (
    ALL_MODEL_COLS,
    CAT_FEATURES,
    HybridSpendPipeline,
    NUM_FEATURES_COMMON,
    build_spend_pipes,
    forecast_q4_autoregressive,
    prepare_spend_types,
)
from ml.model.uplift_model import (
    CASHBACK_PENALTY,
    HORIZON_MONTHS,
    RATE_GRID,
    UPLIFT_ALL_COLS,
    HybridUpliftPipeline,
    add_uplift_features,
    build_uplift_pipes,
    score_q4_rates,
)
from ml.optimizer.milp_optimizer import optimize_portfolio_milp
from ml.preprocessing.seg_preprocess import (
    build_segmentation_table,
    prepare_kmeans_matrix,
)
from ml.preprocessing.table_preprocess import (
    BIZ_GROUP_ORDER,
    CATEGORY_BIZ_GROUP,
    DISCRETIONARY_GROUPS,
    preprocess_2024,
    preprocess_cards,
    preprocess_transactions,
    preprocess_users,
)

BIZ_GROUP_LABELS_RU = {
    "A_everyday": "Повседневные траты",
    "B_dining_leisure": "Кафе и досуг",
    "C_lifestyle": "Стиль и покупки",
    "D_auto_transport": "Авто и транспорт",
    "E_home_health_util": "Дом, здоровье и ЖКХ",
    "F_travel": "Путешествия",
}


def _ensure_model_columns(
    df: pd.DataFrame,
    cols: List[str],
    cat_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    cat_set = set(cat_cols or CAT_FEATURES)
    out = df.copy()
    for col in cols:
        if col not in out.columns:
            out[col] = "unknown" if col in cat_set else 0.0
    return out


def _add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    parts = out["month"].astype(str).str.split("-", expand=True)
    years = parts[0].astype(int)
    months = parts[1].astype(int)
    out["year"] = years
    out["month_num"] = months
    out["t_idx"] = (years - 2024) * 12 + (months - 1)
    out["month_idx"] = out["t_idx"]
    angle = 2.0 * np.pi * months / 12.0
    out["month_sin"] = np.sin(angle)
    out["month_cos"] = np.cos(angle)
    out["is_q4"] = months.isin([10, 11, 12]).astype(float)
    return out


def _merge_user_seg_and_fill_cards(
    df: pd.DataFrame,
    seg_table: pd.DataFrame,
) -> pd.DataFrame:
    out = df.copy()
    seg_extra_cols = [
        c
        for c in (
            "has_kids",
            "log_spend_2024",
            "online_share_2024",
            "spend_to_income_clipped",
            "discretionary_share",
        )
        if c in seg_table.columns and c not in out.columns
    ]
    if seg_extra_cols:
        out = out.merge(
            seg_table[["user_id"] + seg_extra_cols].drop_duplicates("user_id"),
            on="user_id",
            how="left",
        )
    for col in seg_extra_cols:
        out[col] = out[col].fillna(0.0)
    for col in ("cards_in_tbl", "has_credit_card", "has_prepaid_card", "log_credit_limit"):
        if col in out.columns:
            out[col] = out[col].fillna(0.0)
    return out


def _build_causal_spend_panel(
    cmc: pd.DataFrame,
    prep24: pd.DataFrame,
    users_clean: pd.DataFrame,
    cards_agg: pd.DataFrame,
    offers_log: pd.DataFrame,
    seg_table: Optional[pd.DataFrame] = None,
    end_month: str = "2025-09",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Construct causal monthly panel across 2024-01..2025-09 for S0 organic modeling."""
    months = pd.period_range("2024-01", end_month, freq="M").astype(str).tolist()
    pairs = prep24[["user_id", "category_id"]].drop_duplicates().reset_index(drop=True)

    panel = pairs.assign(_k=1).merge(
        pd.DataFrame({"month": months, "_k": 1}), on="_k", how="inner"
    ).drop(columns=["_k"])

    cmc_sub = cmc[cmc["month"] <= end_month][
        ["user_id", "category_id", "month", "spend_rub", "n_tx"]
    ].copy()
    panel = panel.merge(cmc_sub, on=["user_id", "category_id", "month"], how="left")
    panel["spend_rub"] = panel["spend_rub"].fillna(0.0).clip(lower=0.0)
    panel["n_tx"] = panel["n_tx"].fillna(0.0)

    offers_sub = offers_log[offers_log["month"] <= end_month][
        ["user_id", "category_id", "month", "rate_pct"]
    ].drop_duplicates(["user_id", "category_id", "month"])
    offers_sub = offers_sub.rename(columns={"rate_pct": "offer_rate_pct"})
    panel = panel.merge(offers_sub, on=["user_id", "category_id", "month"], how="left")
    panel["is_offered"] = panel["offer_rate_pct"].notna().astype(int)
    panel["offer_rate_pct"] = panel["offer_rate_pct"].fillna(0.0)

    # Static features from prep24, users, cards, seg_table
    prep24_cols = [c for c in prep24.columns if c not in ("user_id", "category_id")]
    panel = panel.merge(
        prep24[["user_id", "category_id"] + prep24_cols],
        on=["user_id", "category_id"],
        how="left",
    )
    user_cols = [c for c in users_clean.columns if c != "user_id"]
    if user_cols:
        panel = panel.merge(users_clean, on="user_id", how="left")
    card_cols = [c for c in cards_agg.columns if c != "user_id"]
    if card_cols:
        panel = panel.merge(cards_agg, on="user_id", how="left")
    if seg_table is not None:
        panel = _merge_user_seg_and_fill_cards(panel, seg_table)
    else:
        for col in ("cards_in_tbl", "has_credit_card", "has_prepaid_card", "log_credit_limit"):
            if col in panel.columns:
                panel[col] = panel[col].fillna(0.0)

    panel = panel.sort_values(["user_id", "category_id", "month"]).reset_index(drop=True)
    panel["clean_spend"] = np.where(
        panel["is_offered"] == 0,
        panel["spend_rub"],
        panel["s0_monthly"].fillna(0.0),
    )

    grp = panel.groupby(["user_id", "category_id"], sort=False)
    panel["lag_1"] = grp["clean_spend"].shift(1).fillna(panel["s0_monthly"].fillna(0.0))
    panel["lag_2"] = grp["clean_spend"].shift(2).fillna(panel["s0_monthly"].fillna(0.0))
    panel["lag_3"] = grp["clean_spend"].shift(3).fillna(panel["s0_monthly"].fillna(0.0))
    panel["roll_mean_3"] = (panel["lag_1"] + panel["lag_2"] + panel["lag_3"]) / 3.0
    panel["roll3_mean"] = panel["roll_mean_3"]
    panel["log_lag_1"] = np.log1p(panel["lag_1"].clip(lower=0.0))
    panel["log_lag_2"] = np.log1p(panel["lag_2"].clip(lower=0.0))
    panel["log_lag_3"] = np.log1p(panel["lag_3"].clip(lower=0.0))
    panel["log_roll_3"] = np.log1p(panel["roll_mean_3"].clip(lower=0.0))
    panel["zero_months_last3"] = (
        (panel["lag_1"] == 0).astype(int)
        + (panel["lag_2"] == 0).astype(int)
        + (panel["lag_3"] == 0).astype(int)
    ).astype(float)

    panel["past_months"] = grp.cumcount().astype(float)
    panel["_active_flag"] = (panel["clean_spend"] > 0).astype(float)
    panel["cum_spend"] = (
        grp["clean_spend"].cumsum() - panel["clean_spend"]
    ).clip(lower=0.0)
    panel["cum_active"] = (
        grp["_active_flag"].cumsum() - panel["_active_flag"]
    ).clip(lower=0.0)
    panel = panel.drop(columns=["_active_flag"])

    denom = np.maximum(panel["past_months"], 1.0)
    panel["hist_mean_spend"] = panel["cum_spend"] / denom
    panel["expanding_mean_spend"] = panel["hist_mean_spend"]
    panel["log_hist_mean"] = np.log1p(panel["hist_mean_spend"].clip(lower=0.0))
    panel["hist_zero_flag"] = (panel["cum_spend"] == 0).astype(float)
    panel["hist_active_share"] = panel["cum_active"] / denom
    panel["active_share_past"] = panel["hist_active_share"]
    panel["trend_vs_hist"] = (panel["roll_mean_3"] / (panel["hist_mean_spend"] + 1.0)).clip(0.0, 5.0)

    is_disc = panel["biz_group"].isin(DISCRETIONARY_GROUPS).astype(float)
    panel["_disc_cum"] = panel["cum_spend"] * is_disc
    panel["user_hist_spend_mo"] = panel.groupby(["user_id", "month"])["hist_mean_spend"].transform("sum")
    panel["log_user_hist_spend"] = np.log1p(panel["user_hist_spend_mo"].clip(lower=0.0))
    panel["cat_hist_share"] = panel["hist_mean_spend"] / (panel["user_hist_spend_mo"] + 1.0)
    income_col = panel.get("income_rub_year", pd.Series(1.0, index=panel.index)).fillna(1.0).clip(lower=1.0)
    panel["spend_to_income_hist"] = (panel["user_hist_spend_mo"] * 12.0 / income_col).clip(upper=2.0)
    user_cum_tot = panel.groupby(["user_id", "month"])["cum_spend"].transform("sum").clip(lower=1.0)
    user_disc_tot = panel.groupby(["user_id", "month"])["_disc_cum"].transform("sum")
    panel["discretionary_share_hist"] = user_disc_tot / user_cum_tot
    panel = panel.drop(columns=["_disc_cum"])

    panel["log1p_s0_monthly"] = np.log1p(panel["s0_monthly"].fillna(0.0).clip(lower=0.0))
    panel["log1p_income"] = np.log1p(panel.get("income_rub_year", pd.Series(0.0, index=panel.index)).fillna(0.0).clip(lower=0.0))
    panel["ratio_spend_to_s0_2024"] = np.where(
        panel["s0_monthly"].fillna(0.0) > 1.0,
        panel["lag_1"] / panel["s0_monthly"].fillna(1.0),
        0.0,
    )

    panel = _add_calendar_features(panel)
    panel = _ensure_model_columns(panel, ALL_MODEL_COLS, CAT_FEATURES)

    # Organic-only rows after 2024-03 for stable causal training
    train_organic = prepare_spend_types(
        panel[(panel["is_offered"] == 0) & (panel["month"] >= "2024-04")].copy()
    )
    sep_2025 = prepare_spend_types(panel[panel["month"] == end_month].copy())
    return panel, train_organic, sep_2025


def _build_uplift_datasets(
    panel: pd.DataFrame,
    q4_forecast_df: pd.DataFrame,
    prep24: pd.DataFrame,
    users_clean: pd.DataFrame,
    cards_agg: pd.DataFrame,
    offers_log: pd.DataFrame,
    spend_model: HybridSpendPipeline,
    seg_table: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare 2025 treated training table and Q4 candidate feature table for uplift scoring."""
    offers_2025 = offers_log[
        (offers_log["month"] >= "2025-01") & (offers_log["month"] <= "2025-09")
    ].copy()
    offers_2025["category_id"] = offers_2025["category_id"].astype(int)
    n_offers_um = (
        offers_2025.groupby(["user_id", "month"], as_index=False)["category_id"]
        .nunique()
        .rename(columns={"category_id": "n_offers_same_month"})
    )

    # Match treated rows in the panel to obtain causal organic baseline S0_base
    treated_panel = panel.merge(
        offers_2025[["user_id", "category_id", "month", "rate_pct"]].drop_duplicates(
            ["user_id", "category_id", "month"]
        ),
        on=["user_id", "category_id", "month"],
        how="inner",
    )
    if not treated_panel.empty:
        treated_panel["s0_base"] = treated_panel["s0_monthly"].fillna(0.0).clip(lower=0.0)
        treated_panel["target_spend"] = treated_panel["spend_rub"].clip(lower=0.0)
        treated_panel["lag1_org"] = treated_panel["lag_1"].clip(lower=0.0)
        treated_panel["log_lag1_org"] = np.log1p(treated_panel["lag1_org"])

        # Previous month offer flag
        prev_offers = offers_log[["user_id", "category_id", "month"]].drop_duplicates().copy()
        prev_p = pd.PeriodIndex(prev_offers["month"], freq="M") + 1
        prev_offers["month"] = prev_p.astype(str)
        prev_offers["had_offer_prev_month"] = 1
        treated_panel = treated_panel.merge(
            prev_offers, on=["user_id", "category_id", "month"], how="left"
        )
        treated_panel["had_offer_prev_month"] = (
            treated_panel["had_offer_prev_month"].fillna(0).astype(int)
        )
        treated_panel = treated_panel.merge(n_offers_um, on=["user_id", "month"], how="left")
        treated_panel["n_offers_same_month"] = treated_panel["n_offers_same_month"].fillna(1)
        treated_panel["s0_2024_monthly"] = treated_panel["s0_monthly"].fillna(0.0)
        if seg_table is not None:
            treated_panel = _merge_user_seg_and_fill_cards(treated_panel, seg_table)
        treated_panel = _ensure_model_columns(treated_panel, UPLIFT_ALL_COLS, CAT_FEATURES)
        treated_panel = add_uplift_features(treated_panel)
    else:
        treated_panel = pd.DataFrame()

    # Build Q4 candidate baseline frame per (user_id, category_id)
    pred_col = (
        "pred_spend_rub"
        if "pred_spend_rub" in q4_forecast_df.columns
        else ("pred_spend" if "pred_spend" in q4_forecast_df.columns else "s0_pred")
    )
    q4_agg = (
        q4_forecast_df.groupby(["user_id", "category_id"], as_index=False)[pred_col]
        .mean()
        .rename(columns={pred_col: "s0_base"})
    )
    sep_lags = panel[panel["month"] == "2025-09"][
        ["user_id", "category_id", "clean_spend", "is_offered"]
    ].rename(
        columns={"clean_spend": "lag1_org", "is_offered": "had_offer_prev_month"}
    )

    q4_base = prep24.merge(q4_agg, on=["user_id", "category_id"], how="inner")
    q4_base = q4_base.merge(sep_lags, on=["user_id", "category_id"], how="left")
    q4_base["lag1_org"] = q4_base["lag1_org"].fillna(q4_base["s0_monthly"]).clip(lower=0.0)
    q4_base["log_lag1_org"] = np.log1p(q4_base["lag1_org"])
    q4_base["had_offer_prev_month"] = q4_base["had_offer_prev_month"].fillna(0).astype(int)
    q4_base["s0_2024_monthly"] = q4_base["s0_monthly"].fillna(0.0)
    raw_q4_s0 = q4_base["s0_base"].clip(lower=0.0)
    s0_scale = float(q4_base["s0_2024_monthly"].sum()) / max(float(raw_q4_s0.sum()), 1.0)
    q4_base["s0_base"] = 0.5 * (raw_q4_s0 * s0_scale) + 0.5 * q4_base["s0_2024_monthly"]
    q4_base["month"] = "2025-11"
    q4_base = _add_calendar_features(q4_base)

    user_cols = [c for c in users_clean.columns if c != "user_id"]
    if user_cols:
        q4_base = q4_base.merge(users_clean, on="user_id", how="left")
    card_cols = [c for c in cards_agg.columns if c != "user_id"]
    if card_cols:
        q4_base = q4_base.merge(cards_agg, on="user_id", how="left")
    if seg_table is not None:
        q4_base = _merge_user_seg_and_fill_cards(q4_base, seg_table)
    else:
        for col in ("cards_in_tbl", "has_credit_card", "has_prepaid_card", "log_credit_limit"):
            if col in q4_base.columns:
                q4_base[col] = q4_base[col].fillna(0.0)

    q4_base = _ensure_model_columns(
        q4_base,
        [c for c in UPLIFT_ALL_COLS if c not in ("rate_pct", "log_rate", "n_offers_same_month", "rate_x_logs0", "rate_x_not_sal", "rate_x_is_zero", "rate_x_cards", "rate_x_mc")],
        CAT_FEATURES,
    )
    return treated_panel, q4_base


CANONICAL_SEGMENT_NAMES: Dict[int, str] = {
    0: "Топливо и локальные покупки",
    1: "Рестораны и питание вне дома",
    2: "Повседневное потребление",
    3: "Дорожная мобильность",
    4: "Разнообразное потребление",
}


def _fit_behavioral_kmeans_k5(
    tx_df: pd.DataFrame,
    users_df: pd.DataFrame,
    categories_df: pd.DataFrame,
    seg_table: pd.DataFrame,
) -> pd.DataFrame:
    """Reproduce ml/segmentation.ipynb K=5 clustering on 2024 error-free positive spend."""
    from sklearn.preprocessing import StandardScaler

    tx_clean = tx_df[
        tx_df["error"].isna()
        & (tx_df["amount_rub"] > 0)
        & (tx_df["ts"].astype(str).str.slice(0, 4) == "2024")
    ].copy()

    base = (
        tx_clean.groupby("user_id")
        .agg(total_spending=("amount_rub", "sum"), purchases=("amount_rub", "count"))
        .reset_index()
    )
    base["monthly_spending"] = base["total_spending"] / 12.0
    base["monthly_purchases"] = base["purchases"] / 12.0

    cat_names = categories_df.set_index("category_id")["name"].to_dict()
    client_cat = (
        tx_clean.groupby(["user_id", "category_id"])["amount_rub"]
        .sum()
        .unstack(fill_value=0.0)
    )
    client_cat.columns = [cat_names.get(cid, str(cid)) for cid in client_cat.columns]
    cat_shares = client_cat.div(client_cat.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0) * 100.0

    features_2024 = base.set_index("user_id").join(cat_shares, how="left")
    cat_cols = [str(name) for name in categories_df["name"] if str(name) in features_2024.columns]
    x_mat = features_2024[["monthly_spending", "monthly_purchases"] + cat_cols].copy()
    x_mat["monthly_spending"] = np.log1p(x_mat["monthly_spending"].clip(lower=0.0))
    x_mat["monthly_purchases"] = np.log1p(x_mat["monthly_purchases"].clip(lower=0.0))

    x_scaled = StandardScaler().fit_transform(x_mat)
    km = KMeans(n_clusters=5, random_state=42, n_init=20, max_iter=300)
    raw_labels = km.fit_predict(x_scaled)

    prof = cat_shares.loc[features_2024.index].copy()
    prof["_raw"] = raw_labels
    cluster_means = prof.groupby("_raw").mean()

    remaining = set(cluster_means.index.tolist())
    raw_to_canon: Dict[int, int] = {}

    def _pick(target_id: int, col_names: List[str]) -> None:
        avail = [c for c in col_names if c in cluster_means.columns]
        best_raw = max(
            remaining,
            key=lambda rc: float(cluster_means.loc[rc, avail].sum()) if avail else -rc,
        )
        raw_to_canon[best_raw] = target_id
        remaining.remove(best_raw)

    _pick(0, ["АЗС", "Магазины у дома"])
    _pick(1, ["Рестораны и бары", "Фастфуд"])
    _pick(2, ["Универмаги и дискаунтеры", "Супермаркеты", "Аптеки"])
    _pick(3, ["Платные дороги", "Такси"])
    last_raw = next(iter(remaining))
    raw_to_canon[last_raw] = 4

    mapped = pd.Series([raw_to_canon[int(r)] for r in raw_labels], index=features_2024.index)
    all_users = pd.DataFrame({"user_id": users_df["user_id"].drop_duplicates().astype(int)})
    out = seg_table.merge(all_users, on="user_id", how="right") if "user_id" in seg_table.columns else all_users
    out["segment_id"] = out["user_id"].map(mapped).fillna(4).astype(int)
    return out


def _assign_and_describe_segments(
    seg_df: pd.DataFrame,
    segments_csv: Optional[Path] = None,
    n_clusters: int = 5,
    tx_df: Optional[pd.DataFrame] = None,
    users_df: Optional[pd.DataFrame] = None,
    categories_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Cluster users (or load external segment assignments) and build behavioral portraits."""
    out = seg_df.copy()
    if segments_csv is not None and segments_csv.exists():
        ext = pd.read_csv(segments_csv)
        seg_col = "segment_id" if "segment_id" in ext.columns else "cluster"
        ext = ext[["user_id", seg_col]].rename(columns={seg_col: "segment_id"})
        out = out.merge(ext.drop_duplicates("user_id"), on="user_id", how="left")
        out["segment_id"] = out["segment_id"].fillna(4).astype(int)
    elif int(n_clusters) == 5 and tx_df is not None and users_df is not None and categories_df is not None:
        out = _fit_behavioral_kmeans_k5(tx_df, users_df, categories_df, out)
    else:
        x_scaled, _, _ = prepare_kmeans_matrix(out)
        k = min(int(n_clusters), max(1, len(out)))
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        out["segment_id"] = km.fit_predict(x_scaled).astype(int)

    # Determine spending tier quantiles across cluster medians
    cluster_medians = out.groupby("segment_id")["spend_to_income"].median()
    q33 = float(cluster_medians.quantile(0.33)) if len(cluster_medians) >= 3 else 0.3
    q66 = float(cluster_medians.quantile(0.66)) if len(cluster_medians) >= 3 else 0.6

    share_cols = [f"share_{g}" for g in BIZ_GROUP_ORDER if f"share_{g}" in out.columns]
    total_users = max(len(out), 1)
    portraits: List[Dict[str, Any]] = []
    seg_names: Dict[int, str] = {}

    for seg_id, grp in out.groupby("segment_id", sort=True):
        med_sti = float(grp["spend_to_income"].median())
        if med_sti >= q66:
            tier = "Высокая активность"
        elif med_sti <= q33:
            tier = "Умеренная активность"
        else:
            tier = "Базовая активность"

        group_means = {}
        for col in share_cols:
            g_name = col.replace("share_", "", 1)
            group_means[g_name] = round(float(grp[col].mean()), 4)

        top_group = max(group_means, key=group_means.get) if group_means else "A_everyday"
        top_group_ru = BIZ_GROUP_LABELS_RU.get(top_group, top_group)
        label = CANONICAL_SEGMENT_NAMES.get(int(seg_id), f"Сегмент {int(seg_id) + 1} · {tier}")
        seg_names[int(seg_id)] = label

        portraits.append(
            {
                "segment_id": int(seg_id),
                "segment_name": label,
                "spending_tier": tier,
                "top_biz_group": top_group,
                "top_biz_group_ru": top_group_ru,
                "n_users": int(len(grp)),
                "share_users_pct": round(100.0 * len(grp) / total_users, 2),
                "median_income_year": round(float(grp["income_rub_year"].median()), 2),
                "median_spend_2024": round(float(grp["spend_2024_total"].median()), 2),
                "median_spend_to_income": round(med_sti, 4),
                "discretionary_share": round(
                    float(grp["discretionary_share"].mean())
                    if "discretionary_share" in grp.columns
                    else 0.0,
                    4,
                ),
                "is_salary_pct": round(
                    100.0 * float(grp["is_salary_client"].mean())
                    if "is_salary_client" in grp.columns
                    else 0.0,
                    2,
                ),
                "uses_app_pct": round(
                    100.0 * float(grp["uses_app"].mean())
                    if "uses_app" in grp.columns
                    else 0.0,
                    2,
                ),
                "group_shares": group_means,
            }
        )

    out["segment_name"] = out["segment_id"].map(seg_names)
    user_segments_df = out[
        ["user_id", "segment_id", "segment_name"]
        + [
            c
            for c in ("income_rub_year", "spend_2024_total", "spend_to_income", "discretionary_share")
            if c in out.columns
        ]
    ].copy()
    return user_segments_df, portraits


def run_pipeline(
    data_dir: str | Path = "data",
    out_dir: str | Path = "artifacts",
    segments_csv: Optional[str | Path] = None,
    budget_share: float = 0.0025,
    lambda_weight: float = 0.3,
    n_clusters: int = 5,
) -> Dict[str, Any]:
    """Execute Steps 1-5 of the ML pipeline and persist artifacts for API/Go backend."""
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Step 1: Load and preprocess tables
    users_df = pd.read_csv(data_path / "users.csv", sep=";")
    cards_df = pd.read_csv(data_path / "cards.csv", sep=";")
    categories_df = pd.read_csv(data_path / "categories.csv", sep=";")
    offers_log = pd.read_csv(data_path / "offers_log.csv", sep=";")
    tx_df = pd.read_csv(data_path / "transactions.csv", sep=";")

    users_clean = preprocess_users(users_df)
    cards_agg = preprocess_cards(cards_df, max_ym="2025-09")
    cmc = preprocess_transactions(tx_df)
    prep24 = preprocess_2024(cmc, users_clean, categories_df, history_end_month="2024-12")

    # Step 2: Behavioral segmentation
    seg_table = build_segmentation_table(users_clean, cards_agg, cmc, history_end_month="2024-12")
    seg_csv_path = Path(segments_csv) if segments_csv else None
    user_segments_df, portraits = _assign_and_describe_segments(
        seg_table,
        segments_csv=seg_csv_path,
        n_clusters=n_clusters,
        tx_df=tx_df,
        users_df=users_df,
        categories_df=categories_df,
    )
    user_segments_df.to_csv(out_path / "user_segments.csv", index=False)
    (out_path / "segment_portraits.json").write_text(
        json.dumps(portraits, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Step 3: Hybrid S0 organic baseline model + Q4 autoregressive forecast
    panel, train_organic, sep_2025 = _build_causal_spend_panel(
        cmc, prep24, users_clean, cards_agg, offers_log, seg_table=seg_table, end_month="2025-09"
    )
    ridge_pipe, cb_pipe = build_spend_pipes()
    spend_model = HybridSpendPipeline(ridge_pipe=ridge_pipe, cb_pipe=cb_pipe)
    x_org = train_organic[ALL_MODEL_COLS]
    y_org = train_organic["spend_rub"].to_numpy(dtype=float)
    spend_model.fit(x_org, y_org)
    spend_model.save(out_path / "spend_model.joblib")

    q4_forecast = forecast_q4_autoregressive(
        spend_model,
        sep_2025,
        future_months=("2025-10", "2025-11", "2025-12"),
    )

    # Step 4: Hybrid Uplift model + Q4 rate grid scoring
    train_uplift, q4_base = _build_uplift_datasets(
        panel=panel,
        q4_forecast_df=q4_forecast,
        prep24=prep24,
        users_clean=users_clean,
        cards_agg=cards_agg,
        offers_log=offers_log,
        spend_model=spend_model,
        seg_table=seg_table,
    )
    u_ridge, u_cb = build_uplift_pipes()
    uplift_model = HybridUpliftPipeline(ridge_pipe=u_ridge, cb_pipe=u_cb)
    uplift_model.fit(
        train_uplift[UPLIFT_ALL_COLS],
        train_uplift["target_spend"].to_numpy(dtype=float),
    )
    uplift_model.save(out_path / "uplift_model.joblib")

    q4_scored_df = score_q4_rates(
        uplift_model,
        q4_base,
        rates=RATE_GRID,
        horizon_months=HORIZON_MONTHS,
        cashback_penalty=1.0 - float(lambda_weight),
    )
    q4_scored_df.to_parquet(out_path / "q4_uplift_scored.parquet", index=False)

    # Step 5: MILP portfolio optimization + submission + validation
    selected_df, summary, submission_df = optimize_portfolio_milp(
        q4_scored_df=q4_scored_df,
        user_segments_df=user_segments_df,
        categories_df=categories_df,
        budget_share=budget_share,
        lambda_weight=lambda_weight,
        uplift_scale=1.0,
        max_cats_per_seg=3,
    )
    sub_path = out_path / "submission.csv"
    submission_df.to_csv(sub_path, sep=";", index=False)

    validation: Dict[str, Any] = {"checked": False, "passed": False, "output": ""}
    checker_path = data_path / "check_submission.py"
    if checker_path.exists():
        proc = subprocess.run(
            [sys.executable, str(checker_path), str(sub_path), "--data", str(data_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        validation = {
            "checked": True,
            "passed": proc.returncode == 0,
            "returncode": int(proc.returncode),
            "output": (proc.stdout + "\n" + proc.stderr).strip(),
        }

    dashboard_data: Dict[str, Any] = {
        "summary": summary,
        "segment_portraits": portraits,
        "selected_offers": selected_df.to_dict(orient="records"),
        "validation": validation,
    }
    (out_path / "dashboard_data.json").write_text(
        json.dumps(dashboard_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    el_ids = set(categories_df.loc[categories_df["eligible"] == 1, "category_id"].astype(int))
    cmc_hist = (
        cmc[(cmc["month"] <= "2025-09") & (cmc["category_id"].isin(el_ids))]
        .groupby("month", as_index=False)["spend_rub"]
        .sum()
        .sort_values("month")
    )
    monthly_history = [
        {"month": str(r.month), "spend_organic": round(float(r.spend_rub), 2)}
        for r in cmc_hist.itertuples(index=False)
    ]
    (out_path / "monthly_history.json").write_text(
        json.dumps(monthly_history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return dashboard_data


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run end-to-end cashback ML pipeline (S0 + Uplift + MILP)."
    )
    parser.add_argument("--data", default="data", help="Input data directory")
    parser.add_argument("--out", default="artifacts", help="Output artifacts directory")
    parser.add_argument(
        "--segments",
        default=None,
        help="Optional precomputed user_segments CSV (overrides KMeans)",
    )
    parser.add_argument(
        "--budget-share",
        type=float,
        default=0.0025,
        help="Cashback budget share of 2024 3-month organic spend (default: 0.0025)",
    )
    parser.add_argument(
        "--lambda-weight",
        type=float,
        default=0.3,
        help="Score trade-off weight lambda; cashback penalty = 1 - lambda (default: 0.3)",
    )
    parser.add_argument(
        "--n-clusters",
        type=int,
        default=5,
        help="Number of behavioral segments for KMeans (default: 5)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    result = run_pipeline(
        data_dir=args.data,
        out_dir=args.out,
        segments_csv=args.segments,
        budget_share=args.budget_share,
        lambda_weight=args.lambda_weight,
        n_clusters=args.n_clusters,
    )
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
