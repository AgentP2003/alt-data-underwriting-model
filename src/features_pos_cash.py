"""Alternative-data features from POS_CASH_balance.csv (point-of-sale / cash loan repayment behavior)."""
import numpy as np
import pandas as pd

from . import config


def build_pos_cash_features() -> pd.DataFrame:
    cols = [
        "SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE", "CNT_INSTALMENT",
        "CNT_INSTALMENT_FUTURE", "NAME_CONTRACT_STATUS", "SK_DPD",
    ]
    pos = pd.read_csv(config.DATA_RAW / "POS_CASH_balance.csv", usecols=cols)

    pos["IS_DPD"] = (pos["SK_DPD"] > 0).astype("int8")
    pos["IS_COMPLETED"] = (pos["NAME_CONTRACT_STATUS"] == "Completed").astype("int8")

    agg = pos.groupby("SK_ID_CURR").agg(
        POS_MONTHS_COUNT=("MONTHS_BALANCE", "count"),
        POS_PREV_LOAN_NUNIQUE=("SK_ID_PREV", "nunique"),
        POS_DPD_MONTH_RATIO=("IS_DPD", "mean"),
        POS_SK_DPD_MAX=("SK_DPD", "max"),
        POS_SK_DPD_MEAN=("SK_DPD", "mean"),
        POS_COMPLETED_RATIO=("IS_COMPLETED", "mean"),
        POS_CNT_INSTALMENT_FUTURE_MEAN=("CNT_INSTALMENT_FUTURE", "mean"),
    )

    del pos
    return agg.reset_index()
