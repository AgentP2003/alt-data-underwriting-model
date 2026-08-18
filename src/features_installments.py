"""Alternative-data features from installments_payments.csv (repayment punctuality/completeness).

This is the most direct "did they actually pay on time and in full" behavioral signal in the
dataset — analogous to a repayment-history feed a telecom/utility bill-pay signal would give for
an NBFC's thin-file customers.
"""
import numpy as np
import pandas as pd

from . import config


def build_installments_features() -> pd.DataFrame:
    cols = [
        "SK_ID_PREV", "SK_ID_CURR", "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT",
        "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT",
    ]
    inst = pd.read_csv(config.DATA_RAW / "installments_payments.csv", usecols=cols)

    # positive = paid late, negative = paid early; NaN DAYS_ENTRY_PAYMENT = never paid
    inst["DAYS_LATE"] = inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]
    inst["IS_LATE"] = (inst["DAYS_LATE"] > 0).astype("int8")
    inst["PAYMENT_RATIO"] = inst["AMT_PAYMENT"] / inst["AMT_INSTALMENT"].replace(0, np.nan)
    inst["IS_UNDERPAID"] = (inst["PAYMENT_RATIO"] < 0.98).astype("int8")

    agg = inst.groupby("SK_ID_CURR").agg(
        INSTAL_COUNT=("NUM_INSTALMENT_NUMBER", "count"),
        INSTAL_PREV_LOAN_NUNIQUE=("SK_ID_PREV", "nunique"),
        INSTAL_DAYS_LATE_MEAN=("DAYS_LATE", "mean"),
        INSTAL_DAYS_LATE_MAX=("DAYS_LATE", "max"),
        INSTAL_LATE_RATIO=("IS_LATE", "mean"),
        INSTAL_PAYMENT_RATIO_MEAN=("PAYMENT_RATIO", "mean"),
        INSTAL_UNDERPAID_RATIO=("IS_UNDERPAID", "mean"),
        INSTAL_AMT_INSTALMENT_MEAN=("AMT_INSTALMENT", "mean"),
        INSTAL_AMT_PAYMENT_MEAN=("AMT_PAYMENT", "mean"),
        INSTAL_DAYS_ENTRY_PAYMENT_MAX=("DAYS_ENTRY_PAYMENT", "max"),  # recency of last payment
    )

    del inst
    return agg.reset_index()
