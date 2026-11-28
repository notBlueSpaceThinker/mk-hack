"""
Единый общий модуль препроцессинга таблиц:
1. Чистка сырых таблиц: preprocess_users, preprocess_cards, preprocess_transactions
2. Витрина 2024 года (органика без акций + база бюджета): preprocess_2024
3. Витрина 2025 года (кампании янв–сен + честные лаги + срез Q4): preprocess_2025
"""

from typing import Tuple

import numpy as np
import pandas as pd

HISTORY_END_MONTH = "2024-12"
CAMPAIGNS_START_MONTH = "2025-01"
ELIGIBLE_CATEGORY_IDS = list(range(1, 23))

CATEGORY_BIZ_GROUP = {
    1: "A_everyday", 2: "A_everyday", 3: "A_everyday",
    5: "B_dining_leisure", 6: "B_dining_leisure", 14: "B_dining_leisure", 20: "B_dining_leisure",
    16: "C_lifestyle", 17: "C_lifestyle", 18: "C_lifestyle", 21: "C_lifestyle",
    4: "D_auto_transport", 8: "D_auto_transport", 9: "D_auto_transport", 10: "D_auto_transport", 11: "D_auto_transport",
    7: "E_home_health_util", 12: "E_home_health_util", 13: "E_home_health_util", 15: "E_home_health_util", 19: "E_home_health_util",
    22: "F_travel",
}
BIZ_GROUP_ORDER = [
    "A_everyday", "B_dining_leisure", "C_lifestyle",
    "D_auto_transport", "E_home_health_util", "F_travel",
]
DISCRETIONARY_GROUPS = ("B_dining_leisure", "C_lifestyle", "F_travel")

MILLION_CITIES = {
    "новосибирск", "екатеринбург", "казань", "нижний новгород", "челябинск",
    "красноярск", "самара", "уфа", "ростов-на-дону", "омск",
    "краснодар", "воронеж", "пермь", "волгоград",
}


# =============================================================================
# 1. БАЗОВАЯ ЧИСТКА СЫРЫХ ТАБЛИЦ
# =============================================================================
def preprocess_transactions(tx: pd.DataFrame) -> pd.DataFrame:
    """Чистит сырые транзакции и агрегирует их до уровня (user_id, month, category_id)."""
    t = tx.copy()
    assert not t["tx_id"].duplicated().any(), "Найдены дубли tx_id"

    t = t.sort_values(["user_id", "ts"]).reset_index(drop=True)
    t["month"] = t["ts"].str.slice(0, 7)
    t["has_error"] = t["error"].notna().astype("int8")
    t["is_online"] = ((t["channel"] == "Online") & (t["amount_rub"] > 0)).astype("int8")
    t["is_nfc"] = ((t["channel"] == "NFC") & (t["amount_rub"] > 0)).astype("int8")
    t["pos_spend"] = np.where(t["amount_rub"] > 0, t["amount_rub"], 0.0)
    t["refund_rub"] = np.where(t["amount_rub"] < 0, -t["amount_rub"], 0.0)
    t["is_pos"] = (t["amount_rub"] > 0).astype("int8")

    cmc = t.groupby(["user_id", "month", "category_id"], as_index=False).agg(
        n_tx=("is_pos", "sum"),
        spend_rub=("pos_spend", "sum"),
        refund_rub=("refund_rub", "sum"),
        cashback_rub=("cashback_rub", "sum"),
        n_errors=("has_error", "sum"),
        n_online=("is_online", "sum"),
        n_nfc=("is_nfc", "sum"),
    )
    return cmc


def preprocess_cards(df: pd.DataFrame, max_ym: str = "2025-09") -> pd.DataFrame:
    """Чистит и сворачивает карты до 1 строки на user_id (без утечки open_ym > max_ym)."""
    c = df[df["open_ym"] <= max_ym].copy()
    c["credit_limit_rub"] = c["credit_limit_rub"].fillna(0.0)

    agg = c.groupby("user_id").agg(
        cards_in_tbl=("card_index", "count"),
        n_debit=("card_type", lambda s: (s == "Debit").sum()),
        n_credit=("card_type", lambda s: (s == "Credit").sum()),
        n_prepaid=("card_type", lambda s: (s == "Prepaid").sum()),
        total_credit_limit=("credit_limit_rub", "sum"),
        max_credit_limit=("credit_limit_rub", "max"),
        has_chip_share=("has_chip", "mean"),
    ).reset_index()
    agg["has_credit_card"] = (agg["n_credit"] > 0).astype("int8")
    agg["has_prepaid_card"] = (agg["n_prepaid"] > 0).astype("int8")
    agg["log_credit_limit"] = np.log1p(agg["total_credit_limit"])
    return agg


def preprocess_users(df: pd.DataFrame) -> pd.DataFrame:
    """Чистит анкету клиентов: удаляет полные дубли, нормализует строки, заполняет пропуски."""
    u = df.copy()
    u = u.drop(columns=["birth_year", "income_kind"])  # Duplicates

    # Normalizing
    u["gender"] = (
        u["gender"].str.strip().str.upper()
        .map(lambda x: "Female" if x.startswith("F") else "Male")
    )
    for col in ["education_level", "marital_status", "housing_type"]:
        u[col] = u[col].str.strip().str.lower().fillna("unknown")

    u["home_city"] = (
        u["home_city"].str.strip().str.lower()
        .replace({"спб": "санкт-петербург", "ростов на дону": "ростов-на-дону"})
    )

    # Fill nans
    u["income_missing"] = u["income_rub_year"].isna().astype("int8")
    u["income_rub_year"] = u["income_rub_year"].fillna(
        u.groupby("segment")["income_rub_year"].transform("median")
    )
    u["children_missing"] = u["children_under18"].isna().astype("int8")
    u["children_under18"] = u["children_under18"].fillna(-1).astype("int8")
    u["has_car_missing"] = u["has_car"].isna().astype("int8")
    u["has_car"] = u["has_car"].fillna(-1).astype("int8")

    # Feature engineering
    u["dti"] = u["total_debt_rub"] / u["income_rub_year"].clip(lower=1)
    u["log_income"] = np.log1p(u["income_rub_year"])
    u["log_debt"] = np.log1p(u["total_debt_rub"])
    u["tenure_years"] = 2025 - u["client_since_year"]
    u["is_msk_spb"] = u["region"].isin(["Москва", "Санкт-Петербург"]).astype("int8")
    u["city_tier"] = np.where(
        u["region"].isin(["Москва", "Санкт-Петербург"]), 2,
        np.where(u["home_city"].isin(MILLION_CITIES), 1, 0)
    ).astype("int8")
    u["region_cat"] = u["region"].astype("category")

    return u


# =============================================================================
# 2. ПРЕПРОЦЕССИНГ 2024 ГОДА (ОРГАНИКА БЕЗ АКЦИЙ + БАЗА БЮДЖЕТА)
# =============================================================================
def preprocess_2024(
    cmc: pd.DataFrame,
    users_clean: pd.DataFrame,
    categories_df: pd.DataFrame,
    history_end_month: str = HISTORY_END_MONTH,
) -> pd.DataFrame:
    """
    Формирует полную статичную витрину 2024 года на сетке (user_id × eligible category_id):
    1 535 × 22 = 33 770 строк.
    - s0_monthly = spend_2024 / 12.0 совпадает 1-в-1 с формулой бюджета в check_submission.py.
    - Включает всех клиентов (в т.ч. без покупок в 2024 г., например user_id = 199).
    """
    el_cats = categories_df.loc[categories_df["eligible"] == 1, ["category_id", "m_c", "r_max_pct"]].copy()
    el_ids = sorted(el_cats["category_id"].tolist())

    grid_24 = pd.MultiIndex.from_product(
        [users_clean["user_id"].values, el_ids],
        names=["user_id", "category_id"],
    ).to_frame(index=False)

    t24 = cmc[(cmc["month"] <= history_end_month) & (cmc["category_id"].isin(el_ids))]
    agg_24 = t24.groupby(["user_id", "category_id"], as_index=False).agg(
        spend_2024=("spend_rub", "sum"),
        refund_2024=("refund_rub", "sum"),
        n_tx_2024=("n_tx", "sum"),
        n_online_2024=("n_online", "sum"),
        n_errors_2024=("n_errors", "sum"),
        active_months_2024=("month", lambda s: s[t24.loc[s.index, "spend_rub"] > 0].nunique()),
    )

    base_2024 = grid_24.merge(agg_24, on=["user_id", "category_id"], how="left")
    zero_cols = [
        "spend_2024", "refund_2024", "n_tx_2024",
        "n_online_2024", "n_errors_2024", "active_months_2024",
    ]
    base_2024[zero_cols] = base_2024[zero_cols].fillna(0.0)

    # Ключевые базовые признаки категории для клиента
    base_2024["s0_monthly"] = base_2024["spend_2024"] / 12.0
    base_2024["log_s0"] = np.log1p(base_2024["s0_monthly"])
    base_2024["is_zero_2024"] = (base_2024["spend_2024"] == 0).astype("int8")
    base_2024["avg_check_cat_2024"] = base_2024["spend_2024"] / base_2024["n_tx_2024"].clip(lower=1.0)

    # Доля категории в общих eligible-тратах клиента за 2024 г.
    user_tot_24 = base_2024.groupby("user_id")["spend_2024"].transform("sum")
    base_2024["cat_share_2024"] = base_2024["spend_2024"] / user_tot_24.clip(lower=1.0)
    base_2024["biz_group"] = base_2024["category_id"].map(CATEGORY_BIZ_GROUP)

    base_2024 = base_2024.merge(el_cats, on="category_id", how="left")
    return base_2024


# =============================================================================
# 3. ПРЕПРОЦЕССИНГ 2025 ГОДА (ПАНЕЛЬ КАМПАНИЙ + ЧЕСТНЫЕ ЛАГИ + СРЕЗ НА Q4)
# =============================================================================
def preprocess_2025(
    cmc: pd.DataFrame,
    base_2024: pd.DataFrame,
    offers_log_df: pd.DataFrame,
    users_clean: pd.DataFrame,
    campaigns_start_month: str = CAMPAIGNS_START_MONTH,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Строит помесячную панель 2025 года (янв–сен 2025, 303 930 строк) и готовую
    витрину признаков на Q4 2025 (2025-10, 33 770 строк) с идентичным набором колонок.

    Лаги (lag1_spend, roll3_spend, had_offer_prev_month) считаются сквозным образом
    от конца 2024 года (2024-10..2024-12 -> 2025-01..2025-09 -> 2025-10),
    поэтому в январе 2025 нет искусственных нулей и строго нет утечки из будущего.

    Возвращает: (panel_2025, infer_q4_2025)
    """
    el_ids = ELIGIBLE_CATEGORY_IDS
    tail_2024_months = ["2024-10", "2024-11", "2024-12"]
    months_2025 = sorted(offers_log_df["month"].unique().tolist())
    infer_month = "2025-10"
    all_months = tail_2024_months + months_2025 + [infer_month]

    full_grid = pd.MultiIndex.from_product(
        [users_clean["user_id"].values, all_months, el_ids],
        names=["user_id", "month", "category_id"],
    ).to_frame(index=False)

    cmc_sub = cmc[
        (cmc["month"].isin(tail_2024_months + months_2025))
        & (cmc["category_id"].isin(el_ids))
    ][["user_id", "month", "category_id", "spend_rub", "n_tx", "refund_rub", "cashback_rub", "n_online"]]

    full_grid = (
        full_grid
        .merge(cmc_sub, on=["user_id", "month", "category_id"], how="left")
        .merge(offers_log_df[["user_id", "month", "category_id", "rate_pct"]],
               on=["user_id", "month", "category_id"], how="left")
    )

    for col in ["spend_rub", "n_tx", "refund_rub", "cashback_rub", "n_online", "rate_pct"]:
        full_grid[col] = full_grid[col].fillna(0.0)
    full_grid["rate_pct"] = full_grid["rate_pct"].astype("int8")

    # Сортируем строго по времени внутри (user_id, category_id) для расчёта лагов без утечек
    full_grid = full_grid.sort_values(["user_id", "category_id", "month"]).reset_index(drop=True)
    grp = full_grid.groupby(["user_id", "category_id"], sort=False)

    full_grid["lag1_spend"] = grp["spend_rub"].shift(1).fillna(0.0)
    full_grid["lag2_spend"] = grp["spend_rub"].shift(2).fillna(0.0)
    full_grid["lag3_spend"] = grp["spend_rub"].shift(3).fillna(0.0)
    full_grid["roll3_spend"] = (
        full_grid["lag1_spend"] + full_grid["lag2_spend"] + full_grid["lag3_spend"]
    ) / 3.0
    full_grid["had_offer_prev_month"] = (grp["rate_pct"].shift(1).fillna(0) > 0).astype("int8")

    # Сколько всего акций у клиента в текущем месяце (0..3)
    full_grid["is_offered"] = (full_grid["rate_pct"] > 0).astype("int8")
    full_grid["n_offers_same_month"] = (
        full_grid.groupby(["user_id", "month"])["is_offered"].transform("sum").astype("int8")
    )

    # Приклеиваем статичные признаки 2024 года и экономику категории
    base_cols = [
        "user_id", "category_id", "s0_monthly", "log_s0", "is_zero_2024",
        "active_months_2024", "avg_check_cat_2024", "cat_share_2024",
        "m_c", "r_max_pct",
    ]
    full_grid = full_grid.merge(base_2024[base_cols], on=["user_id", "category_id"], how="left")
    full_grid["trend_vs_2024"] = full_grid["roll3_spend"] / (full_grid["s0_monthly"] + 1.0)
    full_grid["month_num"] = full_grid["month"].str.slice(5, 7).astype("int8")

    # Разрезаем на обучающую панель 2025 (янв–сен) и стартовую сетку Q4 (2025-10)
    panel_2025 = full_grid[
        (full_grid["month"] >= campaigns_start_month) & (full_grid["month"] < infer_month)
    ].reset_index(drop=True)

    infer_q4_2025 = full_grid[full_grid["month"] == infer_month].drop(
        columns=["spend_rub", "n_tx", "refund_rub", "cashback_rub", "n_online"]
    ).reset_index(drop=True)

    return panel_2025, infer_q4_2025
