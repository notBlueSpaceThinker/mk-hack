"""
Модель отклика на кешбэк (Uplift ΔS) для всех допустимых ставок {1, 2, 3, 5, 7, 10}%.

Архитектура повторяет гибридный паттерн `Korea_ML` (`Ridge + CatBoost на остатках`):
- Обучается на исторических назначениях кешбэка из `offers_log.csv` (13 658 строк за 2025-01..09).
- Таргет: лог-аплифт `y_uplift = log1p(spend_rub) - log1p(s0_base)`, что позволяет одновременно
  предсказывать и процентный рост на существующей базе, и «активацию с нуля» (`s0_base == 0`).
- `ridge_pipe` оценивает линейный эффект ставки, категории и профиля клиента.
- `cb_pipe` (`CatBoostRegressor` с `monotone_constraints={"rate_pct": 1}`) учится на остатках
  `y_uplift - ridge_pred`, гарантируя монотонность отклика по ставке кешбэка.
- `score_q4_rates` оценивает каждую пару `(user_id, category_id)` на всех ставках `<= r_max_pct`
  и считает `deltaS_q4`, `cashback_q4`, `score_q4` и точную цену в бюджете `budget_q4`.
"""

import copy
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
RATE_GRID: List[int] = [1, 2, 3, 5, 7, 10]
CASHBACK_PENALTY = 0.7
HORIZON_MONTHS = 3

UPLIFT_NUM_BASE: List[str] = [
    "s0_base", "log_s0_base", "is_zero_base",
    "active_months_2024", "avg_check_cat_2024", "cat_share_2024",
    "lag1_org", "log_lag1_org", "had_offer_prev_month",
    "m_c", "r_max_pct",
    "age_at_window_end", "city_tier", "log_income", "log_debt", "dti", "credit_score",
    "is_salary_client", "has_deposit", "uses_app", "push_opt_in",
    "cards_in_tbl", "has_credit_card", "has_prepaid_card", "log_credit_limit",
    "log_spend_2024", "online_share_2024", "spend_to_income_clipped", "discretionary_share",
    "has_car", "has_dacha", "has_pet", "has_kids",
]

UPLIFT_TREAT_COLS: List[str] = [
    "rate_pct", "log_rate", "n_offers_same_month",
    "rate_x_logs0", "rate_x_not_sal", "rate_x_is_zero", "rate_x_cards", "rate_x_mc",
]

UPLIFT_NUM_COLS: List[str] = UPLIFT_NUM_BASE + UPLIFT_TREAT_COLS
UPLIFT_RAW_RUBLE_COLS: List[str] = ["s0_base", "avg_check_cat_2024", "lag1_org"]
UPLIFT_RIDGE_NUM_COLS: List[str] = [c for c in UPLIFT_NUM_COLS if c not in UPLIFT_RAW_RUBLE_COLS]

UPLIFT_CAT_COLS: List[str] = [
    "category_id", "biz_group", "segment", "gender",
    "region", "employment_type", "education_level", "marital_status", "housing_type",
]

UPLIFT_ALL_COLS: List[str] = UPLIFT_NUM_COLS + UPLIFT_CAT_COLS


def _clone_cb_pipe(cb_pipe: Pipeline) -> Pipeline:
    """Безопасное клонирование Pipeline с CatBoostRegressor для sklearn 1.6+."""
    prep_clone = clone(cb_pipe.named_steps["preprocess"])
    cb_params = copy.deepcopy(cb_pipe.named_steps["model"].get_params(deep=False))
    return Pipeline([
        ("preprocess", prep_clone),
        ("model", CatBoostRegressor(**cb_params)),
    ])


def add_uplift_features(df: pd.DataFrame) -> pd.DataFrame:
    """Вычисляет интеракции ставки кешбэка с профилем клиента и приводит типы признаков."""
    out = df.copy()
    out["s0_base"] = out["s0_base"].astype("float64")
    out["log_s0_base"] = np.log1p(np.clip(out["s0_base"], 0.0, None))
    out["is_zero_base"] = (out["s0_base"] == 0).astype("float64")
    out["rate_pct"] = out["rate_pct"].astype("float64")
    out["log_rate"] = np.log1p(out["rate_pct"])
    out["n_offers_same_month"] = out["n_offers_same_month"].astype("float64")

    out["rate_x_logs0"] = out["rate_pct"] * out["log_s0_base"]
    out["rate_x_not_sal"] = out["rate_pct"] * (1.0 - out["is_salary_client"].astype("float64"))
    out["rate_x_is_zero"] = out["rate_pct"] * out["is_zero_base"]
    out["rate_x_cards"] = out["rate_pct"] / np.maximum(out["cards_in_tbl"].astype("float64"), 1.0)
    out["rate_x_mc"] = out["rate_pct"] * out["m_c"].astype("float64")

    for col in UPLIFT_NUM_COLS:
        out[col] = out[col].astype("float64")
    for col in UPLIFT_CAT_COLS:
        out[col] = out[col].astype(str)
    return out


def build_uplift_pipes(
    ridge_alpha: float = 50.0,
    cb_iterations: int = 500,
    cb_lr: float = 0.05,
    cb_depth: int = 5,
    cb_l2: float = 10.0,
    cb_rand_str: float = 1.0,
) -> Tuple[Pipeline, Pipeline]:
    """Создаёт `ridge_pipe` и `cb_pipe` (с монотонностью по rate_pct >= 0) для моделирования uplift."""
    ridge_preprocess = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), UPLIFT_RIDGE_NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), UPLIFT_CAT_COLS),
        ],
        remainder="drop",
    )
    ridge_pipe = Pipeline([
        ("preprocess", ridge_preprocess),
        ("model", Ridge(alpha=ridge_alpha, random_state=RANDOM_STATE)),
    ])

    cb_preprocess = ColumnTransformer(
        transformers=[("keep", "passthrough", UPLIFT_ALL_COLS)],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    cb_pipe = Pipeline([
        ("preprocess", cb_preprocess),
        ("model", CatBoostRegressor(
            iterations=cb_iterations,
            learning_rate=cb_lr,
            depth=cb_depth,
            l2_leaf_reg=cb_l2,
            random_strength=cb_rand_str,
            cat_features=UPLIFT_CAT_COLS,
            monotone_constraints={"rate_pct": 1},
            random_seed=RANDOM_STATE,
            verbose=0,
        )),
    ])
    return ridge_pipe, cb_pipe


class EmpiricalRateBaseline(BaseEstimator, RegressorMixin):
    """Статистический бейзлайн: средний множитель роста по (category_id, rate_pct)."""

    def fit(self, X: pd.DataFrame, y_spend: np.ndarray) -> "EmpiricalRateBaseline":
        tmp = X[["category_id", "rate_pct", "s0_base"]].copy()
        tmp["y"] = y_spend
        self.cat_rate_mult_: Dict[Tuple[str, float], float] = (
            tmp.groupby(["category_id", "rate_pct"])
            .apply(lambda g: max(1.0, g["y"].sum() / max(g["s0_base"].sum(), 1.0)))
            .to_dict()
        )
        self.rate_mult_: Dict[float, float] = (
            tmp.groupby("rate_pct")
            .apply(lambda g: max(1.0, g["y"].sum() / max(g["s0_base"].sum(), 1.0)))
            .to_dict()
        )
        self.zero_base_mean_: Dict[float, float] = (
            tmp[tmp["s0_base"] == 0].groupby("rate_pct")["y"].mean().to_dict()
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        cids = X["category_id"].astype(str).values
        rates = X["rate_pct"].astype(float).values
        s0 = X["s0_base"].astype(float).values
        preds = np.zeros(len(X), dtype=float)
        for i in range(len(X)):
            if s0[i] <= 0:
                preds[i] = self.zero_base_mean_.get(rates[i], 0.0)
            else:
                m = self.cat_rate_mult_.get((cids[i], rates[i]), self.rate_mult_.get(rates[i], 1.5))
                preds[i] = s0[i] * m
        return preds

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        return np.maximum(0.0, self.predict(X) - X["s0_base"].to_numpy(dtype=float))


class RidgeUpliftModel(BaseEstimator, RegressorMixin):
    """Линейная модель лог-аплифта с калибровкой смещения в рублях."""

    def __init__(self, ridge_pipe: Optional[Pipeline] = None):
        self.ridge_pipe = ridge_pipe

    def fit(self, X: pd.DataFrame, y_spend: np.ndarray) -> "RidgeUpliftModel":
        self.pipe_ = clone(self.ridge_pipe) if self.ridge_pipe is not None else build_uplift_pipes()[0]
        y_pos = np.clip(y_spend, 0.0, None)
        y_log = np.log1p(y_pos)
        log_s0 = X["log_s0_base"].to_numpy(dtype=float)
        self.max_log_ = float(max(np.max(y_log), 1.0))

        y_uplift = y_log - log_s0
        self.pipe_.fit(X, y_uplift)
        pred_log = np.clip(log_s0 + np.clip(self.pipe_.predict(X), 0.0, None), 0.0, self.max_log_ + 0.5)
        raw = np.expm1(pred_log)
        self.smear_ = float(
            np.clip(np.dot(raw, y_pos) / max(float(np.dot(raw, raw)), 1.0), 0.5, 1.5)
        )
        return self

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        raw_log = X["log_s0_base"].to_numpy(dtype=float) + np.clip(self.pipe_.predict(X), 0.0, None)
        return np.clip(raw_log, 0.0, self.max_log_ + 0.5)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        s0 = X["s0_base"].to_numpy(dtype=float)
        pred = np.clip(np.expm1(self.predict_log(X)) * self.smear_, 0.0, None)
        return np.maximum(pred, s0)

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        return np.maximum(0.0, self.predict(X) - X["s0_base"].to_numpy(dtype=float))


class HybridUpliftPipeline(BaseEstimator, RegressorMixin):
    """
    Гибридная модель отклика на кешбэк (Ridge + CatBoost на остатках):
    1) `ridge_pipe` предсказывает базовый линейный лог-аплифт `log1p(spend) - log1p(s0_base)`.
    2) `cb_pipe` (с monotone_constraints={'rate_pct': 1}) учится на нелинейных остатках.
    """

    def __init__(self, ridge_pipe: Optional[Pipeline] = None, cb_pipe: Optional[Pipeline] = None):
        self.ridge_pipe = ridge_pipe
        self.cb_pipe = cb_pipe

    def fit(self, X: pd.DataFrame, y_spend: np.ndarray) -> "HybridUpliftPipeline":
        r_def, cb_def = build_uplift_pipes()
        self.ridge_pipe_ = clone(self.ridge_pipe) if self.ridge_pipe is not None else r_def
        self.cb_pipe_ = _clone_cb_pipe(self.cb_pipe) if self.cb_pipe is not None else cb_def

        y_pos = np.clip(y_spend, 0.0, None)
        y_log = np.log1p(y_pos)
        log_s0 = X["log_s0_base"].to_numpy(dtype=float)
        self.max_log_ = float(max(np.max(y_log), 1.0))

        y_uplift = y_log - log_s0
        self.ridge_pipe_.fit(X, y_uplift)
        ridge_uplift = self.ridge_pipe_.predict(X)
        residuals = y_uplift - ridge_uplift

        self.cb_pipe_.fit(X, residuals)
        full_uplift = np.clip(ridge_uplift + self.cb_pipe_.predict(X), 0.0, None)
        full_log = np.clip(log_s0 + full_uplift, 0.0, self.max_log_ + 0.5)
        raw = np.expm1(full_log)
        self.smear_ = float(
            np.clip(np.sum(y_pos) / max(float(np.sum(raw)), 1.0), 0.85, 2.0)
        )
        rates_arr = np.round(X["rate_pct"].to_numpy(dtype=float)).astype(int)
        uniq_rates = sorted(set(rates_arr.tolist()))
        rate_mults = []
        for rv in uniq_rates:
            mask = rates_arr == rv
            denom_r = float(np.sum(raw[mask]))
            ratio_r = float(np.sum(y_pos[mask]) / denom_r) if denom_r > 1.0 else self.smear_
            rate_mults.append(float(np.clip(ratio_r, 0.85, 2.0)))
        mono_mults = np.maximum.accumulate(np.asarray(rate_mults, dtype=float))
        self.rate_smear_: Dict[int, float] = {
            rv: float(mv) for rv, mv in zip(uniq_rates, mono_mults)
        }

        cids_arr = X["category_id"].astype(str).to_numpy()
        prior_n = 15.0
        global_mean_raw = float(np.mean(raw)) if len(raw) > 0 else 1.0
        self.cat_rate_smear_: Dict[Tuple[str, int], float] = {}
        for cid in sorted(set(cids_arr.tolist())):
            c_mask = cids_arr == cid
            mean_raw_c = float(np.mean(raw[c_mask])) if np.any(c_mask) else global_mean_raw
            prior_sum_raw = prior_n * max(mean_raw_c, 1.0)
            cat_vals = []
            for rv in RATE_GRID:
                cr_mask = c_mask & (rates_arr == rv)
                prior_r = self.rate_smear_.get(rv, self.smear_)
                if np.any(cr_mask):
                    num_cr = float(np.sum(y_pos[cr_mask])) + prior_sum_raw * prior_r
                    den_cr = max(float(np.sum(raw[cr_mask])) + prior_sum_raw, 1.0)
                    val_cr = float(np.clip(num_cr / den_cr, 0.65, 3.2))
                else:
                    val_cr = float(np.clip(prior_r, 0.65, 3.2))
                cat_vals.append(val_cr)
            mono_cat = np.maximum.accumulate(np.asarray(cat_vals, dtype=float))
            for rv, mv in zip(RATE_GRID, mono_cat):
                self.cat_rate_smear_[(cid, rv)] = float(mv)

        return self

    def predict_uplift_log(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.ridge_pipe_.predict(X) + self.cb_pipe_.predict(X), 0.0, None)

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        raw_log = X["log_s0_base"].to_numpy(dtype=float) + self.predict_uplift_log(X)
        return np.clip(raw_log, 0.0, self.max_log_ + 0.5)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Прогноз месячных трат клиента в категории при акции `X['rate_pct']`."""
        s0 = X["s0_base"].to_numpy(dtype=float)
        cat_rate_map = getattr(self, "cat_rate_smear_", None)
        rate_map = getattr(self, "rate_smear_", None)
        if cat_rate_map:
            cids_arr = X["category_id"].astype(str).to_numpy()
            rates_arr = np.round(X["rate_pct"].to_numpy(dtype=float)).astype(int)
            scale = np.array(
                [
                    cat_rate_map.get(
                        (cid, int(rv)),
                        rate_map.get(int(rv), self.smear_) if rate_map else self.smear_,
                    )
                    for cid, rv in zip(cids_arr, rates_arr)
                ],
                dtype=float,
            )
        elif rate_map:
            rates_arr = np.round(X["rate_pct"].to_numpy(dtype=float)).astype(int)
            scale = np.array(
                [rate_map.get(int(rv), self.smear_) for rv in rates_arr],
                dtype=float,
            )
        else:
            scale = self.smear_
        pred = np.clip(np.expm1(self.predict_log(X)) * scale, 0.0, None)
        return np.maximum(pred, s0)

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Чистый прирост оборота ΔS (руб./мес) от кешбэка."""
        return np.maximum(0.0, self.predict(X) - X["s0_base"].to_numpy(dtype=float))

    def save(self, path: Union[str, Path]) -> None:
        joblib.dump(self, Path(path))

    @classmethod
    def load(cls, path: Union[str, Path]) -> "HybridUpliftPipeline":
        return joblib.load(Path(path))


def score_q4_rates(
    model: Union[HybridUpliftPipeline, RidgeUpliftModel, EmpiricalRateBaseline],
    q4_base_df: pd.DataFrame,
    rates: List[int] = RATE_GRID,
    horizon_months: int = HORIZON_MONTHS,
    cashback_penalty: float = CASHBACK_PENALTY,
    assumed_n_offers: int = 2,
) -> pd.DataFrame:
    """
    Прогоняет модель отклика по всем допустимым ставкам `rate_pct <= r_max_pct` для Q4 2025.

    Важно:
    - `s0_base`: базовая трата для оценки прироста ΔS (из S0_base_forecast.csv или s0_2024_monthly).
    - `s0_2024_monthly`: строго база 2024 года для точного расчёта лимита бюджета по `check_submission.py`.
    """
    rows = []
    for r in rates:
        sub = q4_base_df[q4_base_df["r_max_pct"] >= r].copy()
        sub["rate_pct"] = float(r)
        sub["n_offers_same_month"] = float(assumed_n_offers)
        sub = add_uplift_features(sub)

        pred_mo = model.predict(sub[UPLIFT_ALL_COLS])
        s0_mo = sub["s0_base"].to_numpy(dtype=float)
        dS_q4 = horizon_months * np.maximum(0.0, pred_mo - s0_mo)
        s_q4 = horizon_months * np.maximum(pred_mo, s0_mo)
        cb_q4 = (r / 100.0) * s_q4
        score_q4 = sub["m_c"].to_numpy(dtype=float) * dS_q4 - cashback_penalty * cb_q4
        budget_q4 = horizon_months * (r / 100.0) * sub["s0_2024_monthly"].to_numpy(dtype=float)

        rows.append(pd.DataFrame({
            "user_id": sub["user_id"].astype(int).values,
            "category_id": sub["category_id"].astype(int).values,
            "rate_pct": int(r),
            "m_c": sub["m_c"].values,
            "s0_2024_monthly": sub["s0_2024_monthly"].values,
            "s0_q4": horizon_months * s0_mo,
            "pred_spend_q4": s_q4,
            "deltaS_q4": dS_q4,
            "cashback_q4": cb_q4,
            "score_q4": score_q4,
            "budget_q4": budget_q4,
        }))

    return pd.concat(rows, ignore_index=True)
