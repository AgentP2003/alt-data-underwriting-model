"""Stage 9: turn field-officer form inputs into a model-ready scoring row.

A field officer can realistically type in ~20 intake fields (income, requested amount,
employment, demographics...). They cannot type in 200+ engineered bureau/alternative-data
aggregates -- those come from the applicant's actual credit/transaction history, which a brand
new applicant may not have at all (that's the thin-file story this whole project is about).

Approach: start from a population-median/mode "template" row (real dtypes preserved -- see
build_demo_assets.py for why that matters for XGBoost's categorical splits), overwrite the fields
the officer actually provides, null out bureau/alternative-data columns if the officer indicates
the applicant has no such history (consistent with how missingness is treated everywhere else in
this project), and recompute the engineered application-level ratios so they stay internally
consistent with the raw inputs.
"""
import joblib
import numpy as np
import pandas as pd

from . import config
from .features_application import build_application_features

BUREAU_PREFIX = "BUREAU_"
ALT_PREFIXES = ("PREV_", "INSTAL_", "CC_", "POS_")


def load_template() -> pd.DataFrame:
    # pickle, not parquet -- a parquet round-trip silently drops pandas 'category' dtype back to
    # plain string on this pandas/pyarrow version, which breaks XGBoost's categorical splits.
    return joblib.load(config.DATA_PROCESSED / "demo_template_row.pkl")


def load_category_dtypes() -> dict:
    return joblib.load(config.DATA_PROCESSED / "demo_category_dtypes.pkl")


def build_scoring_row(
    template: pd.DataFrame,
    form: dict,
    has_bureau_history: bool,
    has_alt_history: bool,
    category_dtypes: dict | None = None,
) -> pd.DataFrame:
    row = template.copy()
    if category_dtypes is None:
        category_dtypes = load_category_dtypes()

    row["NAME_CONTRACT_TYPE"] = form["contract_type"]
    row["CODE_GENDER"] = form["gender"]
    row["FLAG_OWN_CAR"] = form["own_car"]
    row["FLAG_OWN_REALTY"] = form["own_realty"]
    row["CNT_CHILDREN"] = form["children"]
    row["CNT_FAM_MEMBERS"] = form["family_members"]
    row["AMT_INCOME_TOTAL"] = form["income"]
    row["AMT_CREDIT"] = form["credit_amount"]
    row["AMT_ANNUITY"] = form["annuity"]
    row["AMT_GOODS_PRICE"] = form["goods_price"]
    row["NAME_EDUCATION_TYPE"] = form["education"]
    row["NAME_FAMILY_STATUS"] = form["family_status"]
    row["NAME_HOUSING_TYPE"] = form["housing_type"]
    row["NAME_INCOME_TYPE"] = form["income_type"]
    row["OCCUPATION_TYPE"] = form["occupation_type"]
    row["ORGANIZATION_TYPE"] = form["organization_type"]
    row["REGION_RATING_CLIENT"] = form["region_rating"]
    row["REGION_RATING_CLIENT_W_CITY"] = form["region_rating"]
    row["DAYS_BIRTH"] = -int(form["age_years"] * 365.25)

    if form["not_currently_employed"]:
        row["DAYS_EMPLOYED"] = np.nan
        row["DAYS_EMPLOYED_ANOM"] = 1
    else:
        row["DAYS_EMPLOYED"] = -int(form["employed_years"] * 365.25)
        row["DAYS_EMPLOYED_ANOM"] = 0

    if form["own_car"] == "Y":
        row["OWN_CAR_AGE"] = form["own_car_age"]
    else:
        row["OWN_CAR_AGE"] = np.nan

    row = build_application_features(row)

    if not has_bureau_history:
        bureau_cols = [c for c in row.columns if c.startswith(BUREAU_PREFIX)]
        row[bureau_cols] = np.nan
        row["THIN_FILE_FLAG"] = 1
    else:
        row["THIN_FILE_FLAG"] = 0

    if not has_alt_history:
        alt_cols = [c for c in row.columns if c.startswith(ALT_PREFIXES)]
        row[alt_cols] = np.nan
        for flag in ("HAS_PREV_APP_HISTORY", "HAS_INSTALLMENT_HISTORY", "HAS_CC_HISTORY", "HAS_POS_HISTORY"):
            row[flag] = 0
    else:
        for flag in ("HAS_PREV_APP_HISTORY", "HAS_INSTALLMENT_HISTORY", "HAS_CC_HISTORY", "HAS_POS_HISTORY"):
            row[flag] = 1

    # pandas 3.0 silently downgrades 'category' dtype to plain 'str' on scalar assignment, which
    # happened repeatedly above (NAME_CONTRACT_TYPE, CODE_GENDER, ...) -- reassert the original
    # training-time categories now, or XGBoost's categorical-split prediction path breaks.
    for col, dtype in category_dtypes.items():
        row[col] = row[col].astype(dtype)

    return row


FORM_CHOICES = {
    "contract_type": ["Cash loans", "Revolving loans"],
    "gender": ["F", "M"],
    "own_car": ["Y", "N"],
    "own_realty": ["Y", "N"],
    "education": ["Secondary / secondary special", "Higher education", "Incomplete higher",
                  "Lower secondary", "Academic degree"],
    "family_status": ["Married", "Single / not married", "Civil marriage", "Separated", "Widow", "Unknown"],
    "housing_type": ["House / apartment", "With parents", "Municipal apartment",
                      "Rented apartment", "Office apartment", "Co-op apartment"],
    "income_type": ["Working", "Commercial associate", "Pensioner", "State servant",
                    "Unemployed", "Student", "Businessman", "Maternity leave"],
    "occupation_type": ["Laborers", "Sales staff", "Core staff", "Managers", "Drivers",
                        "High skill tech staff", "Accountants", "Medicine staff", "Security staff",
                        "Cooking staff", "Cleaning staff", "Private service staff", "Low-skill Laborers",
                        "Waiters/barmen staff", "Secretaries", "Realty agents", "HR staff", "IT staff"],
    "organization_type": ["Business Entity Type 3", "Self-employed", "Government", "Business Entity Type 2",
                          "School", "Kindergarten", "Trade: type 7", "Business Entity Type 1",
                          "Medicine", "XNA", "Other"],
}
