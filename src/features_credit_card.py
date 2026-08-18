"""Alternative-data features from credit_card_balance.csv (revolving utilization/drawings behavior)."""
import numpy as np
import pandas as pd

from . import config


def build_credit_card_features() -> pd.DataFrame:
    cols = [
        "SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL",
        "AMT_DRAWINGS_ATM_CURRENT", "AMT_DRAWINGS_CURRENT", "AMT_PAYMENT_TOTAL_CURRENT",
        "AMT_INST_MIN_REGULARITY", "CNT_DRAWINGS_ATM_CURRENT", "SK_DPD",
    ]
    cc = pd.read_csv(config.DATA_RAW / "credit_card_balance.csv", usecols=cols)

    cc["UTILIZATION"] = cc["AMT_BALANCE"] / cc["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)
    cc["ATM_DRAWING_SHARE"] = (
        cc["AMT_DRAWINGS_ATM_CURRENT"] / cc["AMT_DRAWINGS_CURRENT"].replace(0, np.nan)
    )
    cc["IS_DPD"] = (cc["SK_DPD"] > 0).astype("int8")
    cc["MIN_PAYMENT_SHORTFALL"] = (
        cc["AMT_PAYMENT_TOTAL_CURRENT"] < cc["AMT_INST_MIN_REGULARITY"]
    ).astype("int8")

    agg = cc.groupby("SK_ID_CURR").agg(
        CC_MONTHS_COUNT=("MONTHS_BALANCE", "count"),
        CC_PREV_LOAN_NUNIQUE=("SK_ID_PREV", "nunique"),
        CC_UTILIZATION_MEAN=("UTILIZATION", "mean"),
        CC_UTILIZATION_MAX=("UTILIZATION", "max"),
        CC_ATM_DRAWING_SHARE_MEAN=("ATM_DRAWING_SHARE", "mean"),
        CC_DPD_MONTH_RATIO=("IS_DPD", "mean"),
        CC_SK_DPD_MAX=("SK_DPD", "max"),
        CC_MIN_PAYMENT_SHORTFALL_RATIO=("MIN_PAYMENT_SHORTFALL", "mean"),
        CC_AMT_BALANCE_MEAN=("AMT_BALANCE", "mean"),
        CC_CNT_DRAWINGS_ATM_MEAN=("CNT_DRAWINGS_ATM_CURRENT", "mean"),
    )

    del cc
    return agg.reset_index()
