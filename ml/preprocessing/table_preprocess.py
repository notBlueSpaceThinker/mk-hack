import numpy as np
import pandas as pd



MILLION_CITIES = {
    "новосибирск", "екатеринбург", "казань", "нижний новгород", "челябинск",
    "красноярск", "самара", "уфа", "ростов-на-дону", "омск",
    "краснодар", "воронеж", "пермь", "волгоград"
}


def preprocess_transactions(tx: pd.DataFrame) -> pd.DataFrame:
    t = tx.copy()

    t = t.sort_values(["user_id", "ts"]).reset_index(drop=True)
    t["month"] = t["ts"].str.slice(0, 7)
    t["has_error"] = t["error"].notna().astype("int8")
    t["is_online"] = ((t["channel"] == "Online") & (t["amount_rub"] > 0)).astype("int8")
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
    )
    return cmc


def preprocess_cards(df: pd.DataFrame, max_ym: str = "2025-09") -> pd.DataFrame:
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
    u = df.copy()
    u = u.drop(columns=["birth_year", "income_kind"]) # Duplicants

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
