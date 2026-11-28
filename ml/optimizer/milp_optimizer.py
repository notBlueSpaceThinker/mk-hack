"""MILP portfolio optimizer for segment-level cashback allocation."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp


def _resolve_category_names(
    selected_df: pd.DataFrame,
    categories_df: Optional[pd.DataFrame],
) -> pd.DataFrame:
    if categories_df is None or selected_df.empty:
        if "category_name" not in selected_df.columns:
            selected_df["category_name"] = selected_df["category_id"].astype(str)
        return selected_df

    name_col = None
    for candidate in ("category_name", "name", "title"):
        if candidate in categories_df.columns:
            name_col = candidate
            break
    if name_col is None or "category_id" not in categories_df.columns:
        selected_df["category_name"] = selected_df["category_id"].astype(str)
        return selected_df

    cat_map = categories_df[["category_id", name_col]].drop_duplicates("category_id")
    merged = selected_df.merge(cat_map, on="category_id", how="left")
    if name_col != "category_name":
        merged = merged.rename(columns={name_col: "category_name"})
    merged["category_name"] = merged["category_name"].fillna(
        merged["category_id"].astype(str)
    )
    return merged


def optimize_portfolio_milp(
    q4_scored_df: pd.DataFrame,
    user_segments_df: pd.DataFrame,
    categories_df: Optional[pd.DataFrame] = None,
    budget_share: float = 0.0025,
    lambda_weight: float = 0.3,
    uplift_scale: float = 1.0,
    max_cats_per_seg: int = 3,
    total_budget_limit: Optional[float] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any], pd.DataFrame]:
    """Solve segment-category-rate cashback allocation via MILP.

    Objective:
        Maximize sum(Score) where for each (user, category, rate):
            eff_deltaS = deltaS_q4 * uplift_scale
            eff_spend = max(s0_q4 + eff_deltaS, 0)
            eff_cashback = (rate_pct / 100) * eff_spend
            Score = m_c * eff_deltaS - (1 - lambda_weight) * eff_cashback

    Constraints:
        - Total 2024-equivalent cashback budget <= budget_share * 3 * sum(s0_2024_monthly)
          (unless overridden by total_budget_limit).
        - At most 1 rate per (segment_id, category_id).
        - At most max_cats_per_seg categories per segment_id.
    """
    required_cols = {"user_id", "category_id", "rate_pct", "m_c", "s0_q4", "deltaS_q4"}
    missing = required_cols - set(q4_scored_df.columns)
    if missing:
        raise ValueError(f"q4_scored_df missing required columns: {sorted(missing)}")
    if "user_id" not in user_segments_df.columns or "segment_id" not in user_segments_df.columns:
        raise ValueError("user_segments_df must contain 'user_id' and 'segment_id'")

    df = q4_scored_df.copy()
    if "r_max_pct" in df.columns:
        df = df[df["rate_pct"] <= df["r_max_pct"]].copy()

    seg_cols = ["user_id", "segment_id"]
    if "segment_name" in user_segments_df.columns:
        seg_cols.append("segment_name")
    seg_map = user_segments_df[seg_cols].drop_duplicates("user_id")
    df = df.merge(seg_map, on="user_id", how="inner")
    if df.empty:
        empty_sel = pd.DataFrame(
            columns=[
                "segment_id",
                "category_id",
                "category_name",
                "rate_pct",
                "seg_n_users",
                "seg_s0_q4",
                "seg_deltaS",
                "seg_cashback",
                "seg_score",
                "seg_budget",
                "roi",
            ]
        )
        empty_sub = pd.DataFrame(columns=["user_id", "category_id", "rate_pct"])
        return empty_sel, {
            "budget_limit": 0.0,
            "budget_used": 0.0,
            "budget_utilization_pct": 0.0,
            "total_score": 0.0,
            "total_deltaS": 0.0,
            "total_cashback": 0.0,
            "total_s0_q4": 0.0,
            "n_offers_segments": 0,
            "n_users_covered": 0,
            "n_submission_rows": 0,
            "lambda_weight": float(lambda_weight),
            "budget_share": float(budget_share),
            "uplift_scale": float(uplift_scale),
            "max_cats_per_seg": int(max_cats_per_seg),
            "solver_status": -1,
            "solver_message": "Empty candidate table after segment merge",
        }, empty_sub

    # Compute exact 3-month 2024 baseline spend across unique (user_id, category_id) pairs
    if total_budget_limit is not None:
        budget_limit = float(total_budget_limit)
    elif "s0_2024_monthly" in df.columns:
        base_2024 = df[["user_id", "category_id", "s0_2024_monthly"]].drop_duplicates(
            subset=["user_id", "category_id"]
        )
        total_s0_2024_monthly = float(base_2024["s0_2024_monthly"].clip(lower=0.0).sum())
        budget_limit = float(budget_share) * 3.0 * total_s0_2024_monthly
    else:
        base_q4 = df[["user_id", "category_id", "s0_q4"]].drop_duplicates(
            subset=["user_id", "category_id"]
        )
        budget_limit = float(budget_share) * float(base_q4["s0_q4"].clip(lower=0.0).sum())

    # Dynamic Score & Cashback calculation
    rate_frac = df["rate_pct"].to_numpy(dtype=float) / 100.0
    s0_q4_arr = df["s0_q4"].to_numpy(dtype=float)
    m_c_arr = df["m_c"].to_numpy(dtype=float)
    eff_delta_s = df["deltaS_q4"].to_numpy(dtype=float) * float(uplift_scale)
    eff_spend = np.maximum(s0_q4_arr + eff_delta_s, 0.0)
    eff_cashback = rate_frac * eff_spend
    cashback_penalty = 1.0 - float(lambda_weight)
    eff_score = m_c_arr * eff_delta_s - cashback_penalty * eff_cashback

    if "budget_q4" in df.columns:
        eff_budget = df["budget_q4"].to_numpy(dtype=float)
    elif "s0_2024_monthly" in df.columns:
        eff_budget = 3.0 * rate_frac * df["s0_2024_monthly"].to_numpy(dtype=float)
    else:
        eff_budget = rate_frac * s0_q4_arr

    df["eff_deltaS"] = eff_delta_s
    df["eff_cashback"] = eff_cashback
    df["eff_score"] = eff_score
    df["eff_budget"] = np.maximum(eff_budget, 0.0)

    agg_dict: Dict[str, Tuple[str, str]] = {
        "seg_n_users": ("user_id", "nunique"),
        "seg_s0_q4": ("s0_q4", "sum"),
        "seg_deltaS": ("eff_deltaS", "sum"),
        "seg_cashback": ("eff_cashback", "sum"),
        "seg_score": ("eff_score", "sum"),
        "seg_budget": ("eff_budget", "sum"),
        "avg_m_c": ("m_c", "mean"),
    }
    group_cols = ["segment_id", "category_id", "rate_pct"]
    cand = df.groupby(group_cols, as_index=False).agg(**agg_dict)

    # Only positive-score candidates can improve a maximization objective under <= constraints
    cand_pos = cand[cand["seg_score"] > 0.0].reset_index(drop=True)
    if cand_pos.empty or budget_limit <= 0.0:
        empty_sel = pd.DataFrame(
            columns=[
                "segment_id",
                "category_id",
                "category_name",
                "rate_pct",
                "seg_n_users",
                "seg_s0_q4",
                "seg_deltaS",
                "seg_cashback",
                "seg_score",
                "seg_budget",
                "roi",
            ]
        )
        empty_sub = pd.DataFrame(columns=["user_id", "category_id", "rate_pct"])
        return empty_sel, {
            "budget_limit": float(budget_limit),
            "budget_used": 0.0,
            "budget_utilization_pct": 0.0,
            "total_score": 0.0,
            "total_deltaS": 0.0,
            "total_cashback": 0.0,
            "total_s0_q4": 0.0,
            "n_offers_segments": 0,
            "n_users_covered": 0,
            "n_submission_rows": 0,
            "lambda_weight": float(lambda_weight),
            "budget_share": float(budget_share),
            "uplift_scale": float(uplift_scale),
            "max_cats_per_seg": int(max_cats_per_seg),
            "solver_status": 0,
            "solver_message": "No positive-score candidates within budget",
        }, empty_sub

    n_vars = len(cand_pos)
    c_obj = -cand_pos["seg_score"].to_numpy(dtype=float)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    ubs: list[float] = []

    # Row 0: global budget constraint sum(seg_budget * x) <= budget_limit
    for j, b in enumerate(cand_pos["seg_budget"].to_numpy(dtype=float)):
        if b != 0.0:
            rows.append(0)
            cols.append(j)
            vals.append(b)
    ubs.append(float(budget_limit) * (1.0 - 1e-7))
    row_idx = 1

    # Rows 1..K: at most 1 rate per (segment_id, category_id)
    for _, grp in cand_pos.groupby(["segment_id", "category_id"], sort=False):
        idxs = grp.index.to_numpy()
        rows.extend([row_idx] * len(idxs))
        cols.extend(idxs.tolist())
        vals.extend([1.0] * len(idxs))
        ubs.append(1.0)
        row_idx += 1

    # Rows K+1..M: at most max_cats_per_seg categories per segment_id
    for _, grp in cand_pos.groupby("segment_id", sort=False):
        idxs = grp.index.to_numpy()
        rows.extend([row_idx] * len(idxs))
        cols.extend(idxs.tolist())
        vals.extend([1.0] * len(idxs))
        ubs.append(float(max_cats_per_seg))
        row_idx += 1

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(row_idx, n_vars))
    ub_arr = np.asarray(ubs, dtype=float)
    lb_arr = np.full(row_idx, -np.inf, dtype=float)

    constraints = LinearConstraint(A, lb=lb_arr, ub=ub_arr)
    integrality = np.ones(n_vars, dtype=int)
    bounds = Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars))

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"disp": False},
    )

    if res.x is None:
        raise RuntimeError(f"MILP solver failed (status={res.status}): {res.message}")

    chosen_mask = res.x > 0.5
    selected_df = cand_pos.loc[chosen_mask].copy().reset_index(drop=True)
    selected_df = _resolve_category_names(selected_df, categories_df)

    if "segment_name" in user_segments_df.columns and not selected_df.empty:
        seg_name_map = user_segments_df[["segment_id", "segment_name"]].drop_duplicates(
            "segment_id"
        )
        selected_df = selected_df.merge(seg_name_map, on="segment_id", how="left")

    selected_df["roi"] = np.where(
        selected_df["seg_cashback"] > 1e-9,
        selected_df["seg_score"] / selected_df["seg_cashback"],
        0.0,
    )
    selected_df = selected_df.sort_values(
        ["segment_id", "seg_score"], ascending=[True, False]
    ).reset_index(drop=True)

    # Expand segment decisions to user_id;category_id;rate_pct submission
    if selected_df.empty:
        submission_df = pd.DataFrame(columns=["user_id", "category_id", "rate_pct"])
    else:
        chosen_pairs = selected_df[["segment_id", "category_id", "rate_pct"]]
        submission_df = (
            user_segments_df[["user_id", "segment_id"]]
            .drop_duplicates("user_id")
            .merge(chosen_pairs, on="segment_id", how="inner")
            [["user_id", "category_id", "rate_pct"]]
            .drop_duplicates(subset=["user_id", "category_id"])
            .sort_values(["user_id", "category_id"])
            .reset_index(drop=True)
        )
        submission_df["user_id"] = submission_df["user_id"].astype(int)
        submission_df["category_id"] = submission_df["category_id"].astype(int)
        submission_df["rate_pct"] = submission_df["rate_pct"].astype(int)

        max_per_user = submission_df.groupby("user_id")["category_id"].nunique().max()
        if pd.notna(max_per_user) and int(max_per_user) > int(max_cats_per_seg):
            raise RuntimeError(
                f"Submission violates max_cats_per_seg={max_cats_per_seg}: got {max_per_user}"
            )

    budget_used = float(selected_df["seg_budget"].sum()) if not selected_df.empty else 0.0
    total_score = float(selected_df["seg_score"].sum()) if not selected_df.empty else 0.0
    total_delta_s = float(selected_df["seg_deltaS"].sum()) if not selected_df.empty else 0.0
    total_cashback = float(selected_df["seg_cashback"].sum()) if not selected_df.empty else 0.0
    total_s0_q4 = float(selected_df["seg_s0_q4"].sum()) if not selected_df.empty else 0.0
    n_users_covered = int(submission_df["user_id"].nunique()) if not submission_df.empty else 0

    summary_dict: Dict[str, Any] = {
        "budget_limit": round(budget_limit, 2),
        "budget_used": round(budget_used, 2),
        "budget_utilization_pct": round(
            (100.0 * budget_used / budget_limit) if budget_limit > 0 else 0.0, 2
        ),
        "total_score": round(total_score, 2),
        "total_deltaS": round(total_delta_s, 2),
        "total_cashback": round(total_cashback, 2),
        "total_s0_q4": round(total_s0_q4, 2),
        "n_offers_segments": int(len(selected_df)),
        "n_users_covered": n_users_covered,
        "n_submission_rows": int(len(submission_df)),
        "lambda_weight": float(lambda_weight),
        "budget_share": float(budget_share),
        "uplift_scale": float(uplift_scale),
        "max_cats_per_seg": int(max_cats_per_seg),
        "solver_status": int(res.status),
        "solver_message": str(res.message),
    }
    return selected_df, summary_dict, submission_df
