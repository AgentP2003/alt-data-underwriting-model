"""Alternative-data features from previous_application.csv (prior Home Credit loan applications)."""
import numpy as np
import pandas as pd

from . import config


def build_previous_application_features() -> pd.DataFrame:
    cols = [
        "SK_ID_PREV", "SK_ID_CURR", "NAME_CONTRACT_STATUS", "AMT_APPLICATION", "AMT_CREDIT",
        "AMT_ANNUITY", "AMT_DOWN_PAYMENT", "RATE_DOWN_PAYMENT", "DAYS_DECISION",
        "CNT_PAYMENT", "NFLAG_INSURED_ON_APPROVAL", "NAME_YIELD_GROUP", "CODE_REJECT_REASON",
    ]
    prev = pd.read_csv(config.DATA_RAW / "previous_application.csv", usecols=cols)

    prev["IS_APPROVED"] = (prev["NAME_CONTRACT_STATUS"] == "Approved").astype("int8")
    prev["IS_REFUSED"] = (prev["NAME_CONTRACT_STATUS"] == "Refused").astype("int8")
    prev["CREDIT_TO_APPLICATION_RATIO"] = (
        prev["AMT_CREDIT"] / prev["AMT_APPLICATION"].replace(0, np.nan)
    )

    agg = prev.groupby("SK_ID_CURR").agg(
        PREV_APP_COUNT=("SK_ID_PREV", "nunique"),
        PREV_APPROVED_RATIO=("IS_APPROVED", "mean"),
        PREV_REFUSED_RATIO=("IS_REFUSED", "mean"),
        PREV_REFUSED_COUNT=("IS_REFUSED", "sum"),
        PREV_AMT_APPLICATION_MEAN=("AMT_APPLICATION", "mean"),
        PREV_AMT_CREDIT_MEAN=("AMT_CREDIT", "mean"),
        PREV_AMT_ANNUITY_MEAN=("AMT_ANNUITY", "mean"),
        PREV_CREDIT_TO_APPLICATION_RATIO_MEAN=("CREDIT_TO_APPLICATION_RATIO", "mean"),
        PREV_RATE_DOWN_PAYMENT_MEAN=("RATE_DOWN_PAYMENT", "mean"),
        PREV_CNT_PAYMENT_MEAN=("CNT_PAYMENT", "mean"),
        PREV_INSURED_RATIO=("NFLAG_INSURED_ON_APPROVAL", "mean"),
        PREV_DAYS_DECISION_MAX=("DAYS_DECISION", "max"),  # most recent previous application (recency)
        PREV_DAYS_DECISION_MIN=("DAYS_DECISION", "min"),  # oldest relationship start
    )

    del prev
    return agg.reset_index()
