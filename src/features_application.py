"""Core application-level features: demographic, geographic, and interaction/stability ratios.

These are "core application" fields per the Stage 1 framing — they belong in Model 1 (bureau-only
baseline) alongside the bureau aggregates, not in the alternative-data bucket, matching the
brief's definition of Model 1 as "bureau + core application features". EXT_SOURCE_1/2/3 are
external scoring-bureau-style fields and are treated the same way (core/bureau-adjacent).
"""
import numpy as np
import pandas as pd

DOCUMENT_FLAG_COLS = [f"FLAG_DOCUMENT_{i}" for i in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                                                      15, 16, 17, 18, 19, 20, 21)]
REGION_MISMATCH_COLS = [
    "REG_REGION_NOT_LIVE_REGION", "REG_REGION_NOT_WORK_REGION", "LIVE_REGION_NOT_WORK_REGION",
    "REG_CITY_NOT_LIVE_CITY", "REG_CITY_NOT_WORK_CITY", "LIVE_CITY_NOT_WORK_CITY",
]
EXT_SOURCE_COLS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]


def build_application_features(app: pd.DataFrame) -> pd.DataFrame:
    """Add demographic/geographic/interaction features in place-ish; returns a new DataFrame.

    Expects `app` to already be cleaned (see cleaning.clean_application) so DAYS_EMPLOYED
    anomalies are nulled and DAYS_EMPLOYED_ANOM already exists.
    """
    df = app.copy()

    # --- demographic / stability ---
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df["EMPLOYED_YEARS"] = -df["DAYS_EMPLOYED"] / 365.25
    df["EMPLOYED_TO_AGE_RATIO"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"]
    df["INCOME_PER_FAMILY_MEMBER"] = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"].replace(0, np.nan)
    df["CHILDREN_RATIO"] = df["CNT_CHILDREN"] / df["CNT_FAM_MEMBERS"].replace(0, np.nan)

    # --- income-to-obligation interaction ratios ---
    df["INCOME_TO_CREDIT_RATIO"] = df["AMT_INCOME_TOTAL"] / df["AMT_CREDIT"].replace(0, np.nan)
    df["INCOME_TO_ANNUITY_RATIO"] = df["AMT_INCOME_TOTAL"] / df["AMT_ANNUITY"].replace(0, np.nan)
    df["ANNUITY_TO_CREDIT_RATIO"] = df["AMT_ANNUITY"] / df["AMT_CREDIT"].replace(0, np.nan)
    df["CREDIT_TO_GOODS_RATIO"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"].replace(0, np.nan)
    df["CREDIT_TO_INCOME_PER_MEMBER_RATIO"] = (
        df["AMT_CREDIT"] / df["INCOME_PER_FAMILY_MEMBER"].replace(0, np.nan)
    )

    # --- geographic risk / urban-rural proxy ---
    # REGION_POPULATION_RELATIVE: higher = applicant lives in a more densely populated (urban) area
    df["REGION_MISMATCH_COUNT"] = df[REGION_MISMATCH_COLS].sum(axis=1)

    # --- compliance / thoroughness proxy ---
    df["DOCUMENT_COUNT"] = df[DOCUMENT_FLAG_COLS].sum(axis=1)

    # --- external score availability: itself a thin-file signal ---
    df["EXT_SOURCE_MEAN"] = df[EXT_SOURCE_COLS].mean(axis=1)
    df["EXT_SOURCE_STD"] = df[EXT_SOURCE_COLS].std(axis=1)
    df["EXT_SOURCE_MISSING_COUNT"] = df[EXT_SOURCE_COLS].isna().sum(axis=1)

    return df
