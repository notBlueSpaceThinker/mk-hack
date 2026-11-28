from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

try:
    from ml.preprocessing.table_preprocess import (
        BIZ_GROUP_ORDER,
        CATEGORY_BIZ_GROUP,
        DISCRETIONARY_GROUPS,
        HISTORY_END_MONTH,
    )
except ImportError:
    from table_preprocess import (
        BIZ_GROUP_ORDER,
        CATEGORY_BIZ_GROUP,
        DISCRETIONARY_GROUPS,
        HISTORY_END_MONTH,
    )

KMEANS_FEATURE_COLS = [
    "age_at_window_end", "log_income", "log_debt", "dti", "credit_score",
    "city_tier", "segment_ord", "real_estate_count", "has_car", "has_dacha",
    "has_pet", "has_kids", "is_salary_client", "uses_app", "push_opt_in",
    "has_deposit", "tenure_years", "cards_in_tbl", "has_credit_card",
    "has_prepaid_card", "log_credit_limit", "log_spend_2024",
    "log_avg_check_2024", "tx_per_month_2024", "n_active_cats_2024",
    "online_share_2024", "spend_to_income_clipped", "discretionary_share",
    "share_A_everyday", "share_B_dining_leisure", "share_C_lifestyle",
    "share_D_auto_transport", "share_E_home_health_util", "share_F_travel",
    "emp_employed", "emp_pensioner", "emp_self_employed", "emp_student",
    "emp_unemployed",
]

SEGMENT_ORD_MAP = {"mass": 0, "affluent": 1, "premium": 2}
EMPLOYMENT_VALUES = ("employed", "pensioner", "self_employed", "student", "unemployed")


def build_segmentation_table(
    users_clean: pd.DataFrame,
    cards_agg: pd.DataFrame,
    cmc: pd.DataFrame,
    history_end_month: str = HISTORY_END_MONTH,
) -> pd.DataFrame:
    """
    Собирает единую таблицу клиентов (1 строка = 1 клиент) для сегментации KMeans
    и последующего построения бизнес-портретов.

    Использует ТОЛЬКО исторические траты 2024 года (без акций 2025),
    чтобы отделить базовый поведенческий профиль от реакции на кешбэк.
    """
    seg = users_clean.merge(cards_agg, on="user_id", how="left").fillna({
        "cards_in_tbl": 0,
        "n_debit": 0,
        "n_credit": 0,
        "n_prepaid": 0,
        "total_credit_limit": 0.0,
        "max_credit_limit": 0.0,
        "has_chip_share": 0.0,
        "has_credit_card": 0,
        "has_prepaid_card": 0,
        "log_credit_limit": 0.0,
    })
    seg["cards_diff"] = seg["num_cards"] - seg["cards_in_tbl"]

    # 2. Агрегируем базовое покупательское поведение за 2024 год
    t24 = cmc[cmc["month"] <= history_end_month].copy()
    t24["biz_group"] = t24["category_id"].map(CATEGORY_BIZ_GROUP)

    user_tx_24 = t24.groupby("user_id", as_index=False).agg(
        spend_2024_total=("spend_rub", "sum"),
        refund_2024_total=("refund_rub", "sum"),
        n_tx_2024=("n_tx", "sum"),
        n_online_2024=("n_online", "sum"),
        n_errors_2024=("n_errors", "sum"),
        n_active_cats_2024=("category_id", lambda s: s[t24.loc[s.index, "spend_rub"] > 0].nunique()),
        active_months_2024=("month", "nunique"),
    )

    # 3. Доли трат по 6 бизнес-группам (A..F) — только по eligible-категориям из CATEGORY_BIZ_GROUP
    t24_grp = t24[t24["biz_group"].notna()]
    grp_spend = t24_grp.pivot_table(
        index="user_id",
        columns="biz_group",
        values="spend_rub",
        aggfunc="sum",
        fill_value=0.0,
    )
    for g in BIZ_GROUP_ORDER:
        if g not in grp_spend.columns:
            grp_spend[g] = 0.0
    grp_spend = grp_spend[BIZ_GROUP_ORDER]

    grp_total = grp_spend.sum(axis=1)
    grp_shares = grp_spend.div(grp_total.clip(lower=1.0), axis=0).add_prefix("share_")

    # Индекс необязательных («транжирных») трат: Еда/досуг + Лайфстайл + Путешествия
    disc_cols = [f"share_{g}" for g in DISCRETIONARY_GROUPS]
    grp_shares["discretionary_share"] = grp_shares[disc_cols].sum(axis=1)
    grp_shares["spend_2024_elig"] = grp_total

    # 4. Джойним к анкете (left join сохраняет «холодного» клиента user_id = 199)
    seg = (
        seg
        .merge(user_tx_24, on="user_id", how="left")
        .merge(grp_shares.reset_index(), on="user_id", how="left")
    )

    zero_fill_cols = [
        "spend_2024_total", "refund_2024_total", "n_tx_2024", "n_online_2024",
        "n_errors_2024", "n_active_cats_2024", "active_months_2024",
        "discretionary_share", "spend_2024_elig",
    ] + [f"share_{g}" for g in BIZ_GROUP_ORDER]
    seg[zero_fill_cols] = seg[zero_fill_cols].fillna(0.0)

    # 5. Поведенческие коэффициенты («Транжира vs Прижимистый» и интенсивность трат)
    seg["log_spend_2024"] = np.log1p(seg["spend_2024_total"])
    seg["avg_check_2024"] = seg["spend_2024_total"] / seg["n_tx_2024"].clip(lower=1.0)
    seg["log_avg_check_2024"] = np.log1p(seg["avg_check_2024"])
    seg["tx_per_month_2024"] = seg["n_tx_2024"] / 12.0
    seg["online_share_2024"] = seg["n_online_2024"] / seg["n_tx_2024"].clip(lower=1.0)
    seg["refund_share_2024"] = seg["refund_2024_total"] / seg["spend_2024_total"].clip(lower=1.0)

    # spend_to_income: какую долю годового дохода клиент тратит по нашей карте
    seg["spend_to_income"] = seg["spend_2024_total"] / seg["income_rub_year"].clip(lower=1.0)
    seg["spend_to_income_clipped"] = seg["spend_to_income"].clip(upper=2.0)

    # 6. Числовые кодировки категориальных признаков для KMeans
    seg["is_male"] = (seg["gender"] == "Male").astype("int8")
    seg["segment_ord"] = seg["segment"].map(SEGMENT_ORD_MAP).fillna(0).astype("int8")
    seg["has_kids"] = (seg["children_under18"] > 0).astype("int8")
    for emp in EMPLOYMENT_VALUES:
        seg[f"emp_{emp}"] = (seg["employment_type"] == emp).astype("int8")

    return seg


def prepare_kmeans_matrix(
    seg_df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    scaler: Optional[StandardScaler] = None,
) -> Tuple[np.ndarray, List[str], StandardScaler]:
    """
    Отбирает числовые признаки для KMeans и масштабирует их через StandardScaler.
    Если scaler передан (инференс на новых клиентах), вызывает transform вместо fit_transform.
    """
    cols = list(feature_cols) if feature_cols is not None else list(KMEANS_FEATURE_COLS)
    missing = [c for c in cols if c not in seg_df.columns]
    if missing:
        raise KeyError(f"В seg_df не найдены колонки для KMeans: {missing}")

    X = seg_df[cols].astype("float64").to_numpy()
    if np.isnan(X).any() or np.isinf(X).any():
        raise ValueError("В матрице признаков для KMeans обнаружены NaN или Inf")

    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    return X_scaled, cols, scaler
