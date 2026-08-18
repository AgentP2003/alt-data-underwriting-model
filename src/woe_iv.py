"""Weight of Evidence / Information Value utilities — standard credit-risk feature screening.

Convention (Siddiqi, "Credit Risk Scorecards"): TARGET==1 is the "bad"/event outcome.
    WOE_bin = ln( %good_in_bin / %bad_in_bin )
    IV = sum( (%good_in_bin - %bad_in_bin) * WOE_bin )
Positive WOE => bin is safer (more goods than bads relative to overall population).

IV interpretation (standard rule of thumb):
    < 0.02            not predictive
    0.02 - 0.1        weak
    0.1  - 0.3        medium
    0.3  - 0.5        strong
    > 0.5             suspicious (check for leakage)
"""
import numpy as np
import pandas as pd

EPS = 0.5  # additive smoothing for empty bins, avoids log(0) / div-by-0


def _woe_table_from_counts(bin_labels: pd.Series, target: pd.Series) -> pd.DataFrame:
    total_good = (target == 0).sum()
    total_bad = (target == 1).sum()

    tbl = pd.DataFrame({"bin": bin_labels, "target": target})
    grp = tbl.groupby("bin", observed=True)["target"].agg(
        n="count", bad="sum",
    )
    grp["good"] = grp["n"] - grp["bad"]
    grp["bad_rate"] = grp["bad"] / grp["n"]

    good_dist = (grp["good"] + EPS) / (total_good + EPS * len(grp))
    bad_dist = (grp["bad"] + EPS) / (total_bad + EPS * len(grp))

    grp["woe"] = np.log(good_dist / bad_dist)
    grp["iv_contribution"] = (good_dist - bad_dist) * grp["woe"]

    return grp.reset_index()


def calculate_woe_iv(
    df: pd.DataFrame, feature: str, target_col: str = "TARGET",
    bins: int = 10, is_categorical: bool | None = None,
) -> tuple[pd.DataFrame, float]:
    """Return (woe_table, total_iv) for one feature."""
    s = df[feature]
    t = df[target_col]

    if is_categorical is None:
        # pandas 3.0 uses a native "str" dtype for strings (not "object"), so check
        # is_numeric_dtype rather than dtype == object to catch string columns reliably.
        is_categorical = (not pd.api.types.is_numeric_dtype(s)) or (s.nunique() <= 15)

    if is_categorical:
        bin_labels = s.astype("object").where(s.notna(), "Missing")
    else:
        non_null = s.dropna()
        if non_null.nunique() < 2:
            bin_labels = pd.Series(["All"] * len(s), index=s.index)
        else:
            try:
                qbins = pd.qcut(non_null, q=bins, duplicates="drop")
            except ValueError:
                qbins = pd.qcut(non_null, q=min(bins, non_null.nunique()), duplicates="drop")
            bin_labels = pd.Series(index=s.index, dtype="object")
            bin_labels.loc[non_null.index] = qbins.astype(str)
            bin_labels = bin_labels.where(s.notna(), "Missing")

    woe_table = _woe_table_from_counts(bin_labels, t)
    # sort numeric bins in natural order when possible, "Missing" last
    if not is_categorical:
        woe_table["_sort"] = woe_table["bin"].apply(lambda x: (1, 0) if x == "Missing" else (0, x))
        woe_table = woe_table.sort_values("_sort").drop(columns="_sort")

    total_iv = woe_table["iv_contribution"].sum()
    woe_table = woe_table.rename(columns={"bin": feature})
    return woe_table.reset_index(drop=True), float(total_iv)


def compute_iv_for_features(
    df: pd.DataFrame, features: list[str], target_col: str = "TARGET", bins: int = 10,
) -> pd.DataFrame:
    """Batch IV computation. Returns a DataFrame sorted by IV descending."""
    rows = []
    for feat in features:
        try:
            _, iv = calculate_woe_iv(df, feat, target_col=target_col, bins=bins)
            rows.append({"feature": feat, "iv": iv, "n_missing": df[feat].isna().sum(),
                         "pct_missing": df[feat].isna().mean()})
        except Exception as e:
            rows.append({"feature": feat, "iv": np.nan, "n_missing": np.nan,
                         "pct_missing": np.nan, "error": str(e)})
    out = pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)

    def _strength(iv):
        if pd.isna(iv):
            return "error"
        if iv < 0.02:
            return "not predictive"
        if iv < 0.1:
            return "weak"
        if iv < 0.3:
            return "medium"
        if iv < 0.5:
            return "strong"
        return "suspicious (check leakage)"

    out["strength"] = out["iv"].apply(_strength)
    return out
