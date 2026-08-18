"""Bureau-side aggregation features (bureau.csv + bureau_balance.csv -> one row per SK_ID_CURR).

These feed Model 1 (bureau-only baseline) as well as Model 2 (fused).
"""
import numpy as np
import pandas as pd

from . import config

# bureau_balance STATUS: '0'..'5' = DPD buckets (5 = 120+ / written off), 'C' = closed, 'X' = unknown
DPD_STATUS_MAP = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "C": -1, "X": -2}


def _bureau_balance_features() -> pd.DataFrame:
    """Aggregate bureau_balance.csv to one row per SK_ID_BUREAU."""
    cols = ["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"]
    bb = pd.read_csv(config.DATA_RAW / "bureau_balance.csv", usecols=cols)
    bb["STATUS_CODE"] = bb["STATUS"].map(DPD_STATUS_MAP).astype("int8")
    bb["IS_DPD"] = (bb["STATUS_CODE"] > 0).astype("int8")

    agg = bb.groupby("SK_ID_BUREAU").agg(
        BB_MONTHS_COUNT=("MONTHS_BALANCE", "count"),
        BB_MAX_DPD_STATUS=("STATUS_CODE", "max"),
        BB_DPD_MONTHS_COUNT=("IS_DPD", "sum"),
        BB_LAST_MONTHS_BALANCE=("MONTHS_BALANCE", "max"),  # closest to 0 = most recent
    )
    agg["BB_DPD_MONTH_RATIO"] = agg["BB_DPD_MONTHS_COUNT"] / agg["BB_MONTHS_COUNT"]
    del bb
    return agg.reset_index()


def build_bureau_features() -> pd.DataFrame:
    """Return one row per SK_ID_CURR with bureau-derived features (prefixed BUREAU_)."""
    cols = [
        "SK_ID_CURR", "SK_ID_BUREAU", "CREDIT_ACTIVE", "CREDIT_CURRENCY", "DAYS_CREDIT",
        "CREDIT_DAY_OVERDUE", "DAYS_CREDIT_ENDDATE", "DAYS_ENDDATE_FACT",
        "AMT_CREDIT_MAX_OVERDUE", "CNT_CREDIT_PROLONG", "AMT_CREDIT_SUM",
        "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_LIMIT", "AMT_CREDIT_SUM_OVERDUE",
        "CREDIT_TYPE", "DAYS_CREDIT_UPDATE",
    ]
    bureau = pd.read_csv(config.DATA_RAW / "bureau.csv", usecols=cols)

    bb_feat = _bureau_balance_features()
    bureau = bureau.merge(bb_feat, on="SK_ID_BUREAU", how="left")

    bureau["IS_ACTIVE"] = (bureau["CREDIT_ACTIVE"] == "Active").astype("int8")
    bureau["IS_OVERDUE_NOW"] = (bureau["CREDIT_DAY_OVERDUE"] > 0).astype("int8")
    bureau["DEBT_TO_CREDIT_RATIO"] = (
        bureau["AMT_CREDIT_SUM_DEBT"] / bureau["AMT_CREDIT_SUM"].replace(0, np.nan)
    )

    agg = bureau.groupby("SK_ID_CURR").agg(
        BUREAU_LOAN_COUNT=("SK_ID_BUREAU", "nunique"),
        BUREAU_CREDIT_TYPE_NUNIQUE=("CREDIT_TYPE", "nunique"),
        BUREAU_ACTIVE_COUNT=("IS_ACTIVE", "sum"),
        BUREAU_ACTIVE_RATIO=("IS_ACTIVE", "mean"),
        BUREAU_OVERDUE_NOW_COUNT=("IS_OVERDUE_NOW", "sum"),
        BUREAU_OVERDUE_NOW_RATIO=("IS_OVERDUE_NOW", "mean"),
        BUREAU_MAX_DAYS_OVERDUE=("CREDIT_DAY_OVERDUE", "max"),
        BUREAU_MAX_AMT_OVERDUE_EVER=("AMT_CREDIT_MAX_OVERDUE", "max"),
        BUREAU_SUM_AMT_OVERDUE_NOW=("AMT_CREDIT_SUM_OVERDUE", "sum"),
        BUREAU_PROLONG_COUNT=("CNT_CREDIT_PROLONG", "sum"),
        BUREAU_AMT_CREDIT_SUM_TOTAL=("AMT_CREDIT_SUM", "sum"),
        BUREAU_AMT_CREDIT_SUM_MEAN=("AMT_CREDIT_SUM", "mean"),
        BUREAU_AMT_CREDIT_DEBT_TOTAL=("AMT_CREDIT_SUM_DEBT", "sum"),
        BUREAU_AMT_CREDIT_LIMIT_TOTAL=("AMT_CREDIT_SUM_LIMIT", "sum"),
        BUREAU_DEBT_TO_CREDIT_RATIO_MEAN=("DEBT_TO_CREDIT_RATIO", "mean"),
        BUREAU_DAYS_CREDIT_MIN=("DAYS_CREDIT", "min"),  # oldest line
        BUREAU_DAYS_CREDIT_MAX=("DAYS_CREDIT", "max"),  # most recent line opened
        BUREAU_DAYS_CREDIT_UPDATE_MAX=("DAYS_CREDIT_UPDATE", "max"),  # most recent bureau refresh
        BUREAU_BB_MAX_DPD_STATUS=("BB_MAX_DPD_STATUS", "max"),
        BUREAU_BB_DPD_MONTH_RATIO_MEAN=("BB_DPD_MONTH_RATIO", "mean"),
        BUREAU_BB_MONTHS_COUNT_SUM=("BB_MONTHS_COUNT", "sum"),
    )
    agg["BUREAU_AMT_CREDIT_DEBT_TO_SUM_RATIO"] = (
        agg["BUREAU_AMT_CREDIT_DEBT_TOTAL"] / agg["BUREAU_AMT_CREDIT_SUM_TOTAL"].replace(0, np.nan)
    )

    del bureau, bb_feat
    return agg.reset_index()
