"""
Гибридная модель прогнозирования базовых пользовательских трат (без учёта акций/кешбэка).

Архитектура повторяет подход `HybridPipeline` (Ridge + CatBoost на остатках):
- Все исторические признаки (`hist_mean_spend`, `lag_1..3`, `roll_mean_3`, `cat_hist_share`,
  `discretionary_share_hist`) считаются строго каузально (expanding window по прошлым месяцам)
  без подглядывания в конец 2024 года.
- Линейная ветка (`ridge_pipe`): `SimpleImputer + StandardScaler + OneHotEncoder + Ridge`
  на циклических признаках времени (`month_sin`, `month_cos`) и прошлых тратах.
- Бустинговая ветка (`cb_pipe`): `CatBoostRegressor` на сырых календарных и категориальных
  признаках учится на остатках (residuals) `y_log - ridge_pred_log`.
- Итоговый прогноз трат в рублях восстанавливается из `log1p` с Duan smearing-калибровкой.
- `forecast_q4_autoregressive` выполняет векторизованный 3-шаговый прогноз на 2025-10, 2025-11, 2025-12.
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
DISCRETIONARY_GROUPS = ("B_dining_leisure", "C_lifestyle", "F_travel")

NUM_FEATURES_COMMON: List[str] = [
    "hist_mean_spend", "log_hist_mean", "hist_zero_flag", "hist_active_share",
    "cat_hist_share", "user_hist_spend_mo", "log_user_hist_spend",
    "spend_to_income_hist", "discretionary_share_hist",
    "lag_1", "lag_2", "lag_3", "roll_mean_3",
    "log_lag_1", "log_lag_2", "log_lag_3", "log_roll_3",
    "zero_months_last3", "trend_vs_hist", "is_q4", "m_c",
    "age_at_window_end", "city_tier", "log_income", "log_debt", "dti", "credit_score",
    "is_salary_client", "has_deposit", "uses_app", "push_opt_in",
    "cards_in_tbl", "has_credit_card", "has_prepaid_card", "log_credit_limit",
    "has_car", "has_dacha", "has_pet", "has_kids",
]

CYCLIC_TIME_COLS: List[str] = ["month_sin", "month_cos"]
RAW_TIME_COLS: List[str] = ["month_num"]

CAT_FEATURES: List[str] = [
    "category_id", "biz_group", "segment", "gender",
    "region", "employment_type", "education_level", "marital_status", "housing_type",
]

RAW_RUBLE_COLS: List[str] = [
    "hist_mean_spend", "user_hist_spend_mo", "lag_1", "lag_2", "lag_3", "roll_mean_3",
]
RIDGE_NUM_COLS: List[str] = [c for c in NUM_FEATURES_COMMON if c not in RAW_RUBLE_COLS] + CYCLIC_TIME_COLS
CB_ALL_COLS: List[str] = NUM_FEATURES_COMMON + RAW_TIME_COLS + CAT_FEATURES
ALL_MODEL_COLS: List[str] = NUM_FEATURES_COMMON + CYCLIC_TIME_COLS + RAW_TIME_COLS + CAT_FEATURES


def _clone_cb_pipe(cb_pipe: Pipeline) -> Pipeline:
    """Безопасное клонирование Pipeline с CatBoostRegressor для sklearn 1.6+."""
    prep_clone = clone(cb_pipe.named_steps["preprocess"])
    cb_params = copy.deepcopy(cb_pipe.named_steps["model"].get_params(deep=False))
    return Pipeline([
        ("preprocess", prep_clone),
        ("model", CatBoostRegressor(**cb_params)),
    ])


def prepare_spend_types(df: pd.DataFrame) -> pd.DataFrame:
    """Приводит категориальные колонки к str и числовые к float64."""
    out = df.copy()
    for col in CAT_FEATURES:
        out[col] = out[col].astype(str)
    for col in NUM_FEATURES_COMMON + CYCLIC_TIME_COLS + RAW_TIME_COLS:
        out[col] = out[col].astype("float64")
    return out


def build_spend_pipes(
    ridge_alpha: float = 100.0,
    cb_iterations: int = 500,
    cb_lr: float = 0.05,
    cb_depth: int = 6,
    cb_l2: float = 10.0,
    cb_rand_str: float = 1.0,
) -> Tuple[Pipeline, Pipeline]:
    """Создаёт `ridge_pipe` (с циклическим временем) и `cb_pipe` (с сырыми категориями)."""
    ridge_preprocess = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), RIDGE_NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ],
        remainder="drop",
    )
    ridge_pipe = Pipeline([
        ("preprocess", ridge_preprocess),
        ("model", Ridge(alpha=ridge_alpha, random_state=RANDOM_STATE)),
    ])

    cb_preprocess = ColumnTransformer(
        transformers=[("keep", "passthrough", CB_ALL_COLS)],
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
            cat_features=CAT_FEATURES,
            random_seed=RANDOM_STATE,
            verbose=0,
        )),
    ])
    return ridge_pipe, cb_pipe


class HybridSpendPipeline(BaseEstimator, RegressorMixin):
    """
    Гибридная модель прогнозирования базовых пользовательских трат (Ridge + CatBoost на остатках):
    1) `ridge_pipe` оценивает линейный уровень, expanding-базу и сезонность в шкале `log1p(spend)`.
    2) `cb_pipe` учится на остатках `y_log - ridge_pred_log` для учёта нелинейностей.
    """

    def __init__(self, ridge_pipe: Optional[Pipeline] = None, cb_pipe: Optional[Pipeline] = None):
        self.ridge_pipe = ridge_pipe
        self.cb_pipe = cb_pipe

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "HybridSpendPipeline":
        r_default, cb_default = build_spend_pipes()
        self.ridge_pipe_ = clone(self.ridge_pipe) if self.ridge_pipe is not None else r_default
        self.cb_pipe_ = _clone_cb_pipe(self.cb_pipe) if self.cb_pipe is not None else cb_default

        y_pos = np.clip(y, 0.0, None)
        y_log = np.log1p(y_pos)
        self.max_log_ = float(max(np.max(y_log), 1.0))

        self.ridge_pipe_.fit(X, y_log)
        ridge_log = self.ridge_pipe_.predict(X)
        r_raw = np.expm1(np.clip(ridge_log, 0.0, self.max_log_))
        self.ridge_smear_ = float(
            np.clip(np.dot(r_raw, y_pos) / max(float(np.dot(r_raw, r_raw)), 1.0), 0.5, 1.5)
        )

        detrended = y_log - ridge_log
        self.cb_pipe_.fit(X, detrended)
        full_log = ridge_log + self.cb_pipe_.predict(X)
        c_raw = np.expm1(np.clip(full_log, 0.0, self.max_log_))
        self.smear_ = float(
            np.clip(np.dot(c_raw, y_pos) / max(float(np.dot(c_raw, c_raw)), 1.0), 0.5, 1.5)
        )
        return self

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(
            self.ridge_pipe_.predict(X) + self.cb_pipe_.predict(X),
            0.0,
            self.max_log_ + 0.25,
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Прогноз месячных трат клиента в категории (в рублях)."""
        return np.clip(np.expm1(self.predict_log(X)) * self.smear_, 0.0, None)

    def predict_components(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Возвращает прогнозы в рублях для Ridge-ветки и итогового гибрида (для сравнения в таблице)."""
        r_raw_log = self.ridge_pipe_.predict(X)
        r_log = np.clip(r_raw_log, 0.0, self.max_log_ + 0.25)
        c_log = np.clip(r_raw_log + self.cb_pipe_.predict(X), 0.0, self.max_log_ + 0.25)
        return {
            "ridge": np.clip(np.expm1(r_log) * self.ridge_smear_, 0.0, None),
            "common": np.clip(np.expm1(c_log) * self.smear_, 0.0, None),
            "ridge_log": r_log,
            "common_log": c_log,
        }

    def save(self, path: Union[str, Path]) -> None:
        joblib.dump(self, Path(path))

    @classmethod
    def load(cls, path: Union[str, Path]) -> "HybridSpendPipeline":
        return joblib.load(Path(path))


def forecast_q4_autoregressive(
    model: HybridSpendPipeline,
    sep_2025_df: pd.DataFrame,
    future_months: Tuple[str, ...] = ("2025-10", "2025-11", "2025-12"),
) -> pd.DataFrame:
    """
    Векторизованный 3-шаговый авторегрессионный прогноз трат на октябрь–декабрь 2025 года.
    `sep_2025_df` — срез на 2025-09 с колонками `clean_spend`, `cum_spend`, `cum_active`,
    `past_months`, `income_rub_year` и `s0_monthly` (эталон 2024 года).
    """
    cur = sep_2025_df.copy().reset_index(drop=True)
    prev_spend = cur["clean_spend"].to_numpy(dtype=float)
    cum_spend = cur["cum_spend"].to_numpy(dtype=float)
    cum_active = cur["cum_active"].to_numpy(dtype=float)
    past_months = cur["past_months"].to_numpy(dtype=float)
    is_disc = cur["biz_group"].isin(DISCRETIONARY_GROUPS).to_numpy(dtype=float)

    preds_all = []
    for ym in future_months:
        m_num = int(ym.split("-")[1])

        # Обновляем expanding-историю и лаги строго прошлым шагом
        cum_spend = cum_spend + prev_spend
        cum_active = cum_active + (prev_spend > 0).astype(float)
        past_months = past_months + 1.0

        cur["lag_3"] = cur["lag_2"].to_numpy()
        cur["lag_2"] = cur["lag_1"].to_numpy()
        cur["lag_1"] = prev_spend
        cur["roll_mean_3"] = (cur["lag_1"] + cur["lag_2"] + cur["lag_3"]) / 3.0
        cur["log_lag_1"] = np.log1p(cur["lag_1"])
        cur["log_lag_2"] = np.log1p(cur["lag_2"])
        cur["log_lag_3"] = np.log1p(cur["lag_3"])
        cur["log_roll_3"] = np.log1p(cur["roll_mean_3"])
        cur["zero_months_last3"] = (
            (cur["lag_1"] == 0).astype(int)
            + (cur["lag_2"] == 0).astype(int)
            + (cur["lag_3"] == 0).astype(int)
        ).astype("float64")

        cur["hist_mean_spend"] = cum_spend / np.maximum(past_months, 1.0)
        cur["log_hist_mean"] = np.log1p(cur["hist_mean_spend"])
        cur["hist_zero_flag"] = (cum_spend == 0).astype("float64")
        cur["hist_active_share"] = cum_active / np.maximum(past_months, 1.0)
        cur["trend_vs_hist"] = (cur["roll_mean_3"] / (cur["hist_mean_spend"] + 1.0)).clip(0.0, 5.0)

        cur["_cum_tmp"] = cum_spend
        cur["_disc_tmp"] = cum_spend * is_disc
        cur["user_hist_spend_mo"] = cur.groupby("user_id")["hist_mean_spend"].transform("sum")
        cur["log_user_hist_spend"] = np.log1p(cur["user_hist_spend_mo"])
        cur["cat_hist_share"] = cur["hist_mean_spend"] / (cur["user_hist_spend_mo"] + 1.0)
        cur["spend_to_income_hist"] = (
            cur["user_hist_spend_mo"] * 12.0 / cur["income_rub_year"].clip(lower=1.0)
        ).clip(upper=2.0)
        user_cum_tot = cur.groupby("user_id")["_cum_tmp"].transform("sum").clip(lower=1.0)
        user_disc_tot = cur.groupby("user_id")["_disc_tmp"].transform("sum")
        cur["discretionary_share_hist"] = user_disc_tot / user_cum_tot

        cur["month_num"] = float(m_num)
        cur["month_sin"] = np.sin(2.0 * np.pi * m_num / 12.0)
        cur["month_cos"] = np.cos(2.0 * np.pi * m_num / 12.0)
        cur["is_q4"] = 1.0

        X_step = prepare_spend_types(cur)
        pred_step = model.predict(X_step)
        prev_spend = pred_step

        preds_all.append(pd.DataFrame({
            "user_id": cur["user_id"].astype(int).values,
            "category_id": cur["category_id"].astype(int).values,
            "month": ym,
            "pred_spend_rub": pred_step,
            "s0_monthly": cur["s0_monthly"].values,
        }))

    return pd.concat(preds_all, ignore_index=True)
