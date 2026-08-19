"""Application-level cleaning: policy-population and anomaly-handling decisions."""
import numpy as np
import pandas as pd

DAYS_EMPLOYED_ANOM_VALUE = 365243


def clean_application(df: pd.DataFrame) -> pd.DataFrame:
    """Apply Stage 1 policy-population and anomaly decisions to an application table.

    - Drop CODE_GENDER == 'XNA' rows (4 rows, data artifact).
    - Flag DAYS_EMPLOYED == 365243 as DAYS_EMPLOYED_ANOM and null the underlying value
      (placeholder Home Credit uses for "not currently employed", mostly pensioners —
      missingness-as-signal, not a population exclusion).
    """
    df = df.copy()

    if "CODE_GENDER" in df.columns:
        df = df.loc[df["CODE_GENDER"] != "XNA"].copy()

    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_ANOM_VALUE).astype(np.int8)
    df.loc[df["DAYS_EMPLOYED_ANOM"] == 1, "DAYS_EMPLOYED"] = np.nan

    return df
