"""Fit-on-train / transform-anywhere WOE encoder, for the Model 1 WOE-logistic scorecard.

Bin edges and WOE values are learned on the training split only (as in `woe_iv.py`, same
convention: TARGET==1 is bad, WOE=ln(%good/%bad)) and then applied unchanged to validation/test/
scoring data — this is what makes it safe to use as a real model artifact rather than just an
exploratory IV pass.
"""
import numpy as np
import pandas as pd

from .woe_iv import _woe_table_from_counts

MISSING_LABEL = "Missing"
DEFAULT_WOE = 0.0  # neutral fallback for categories/bins never seen at fit time


class WOEEncoder:
    def __init__(self, bins: int = 10):
        self.bins = bins
        self.feature_info: dict[str, dict] = {}

    def fit(self, df: pd.DataFrame, features: list[str], target_col: str) -> "WOEEncoder":
        t = df[target_col]
        for feat in features:
            s = df[feat]
            is_categorical = (not pd.api.types.is_numeric_dtype(s)) or (s.nunique() <= 15)

            if is_categorical:
                labels = s.astype("object").where(s.notna(), MISSING_LABEL)
                woe_tbl = _woe_table_from_counts(labels, t)
                woe_map = dict(zip(woe_tbl["bin"], woe_tbl["woe"]))
                self.feature_info[feat] = {
                    "type": "categorical",
                    "woe_map": woe_map,
                    "missing_woe": woe_map.get(MISSING_LABEL, DEFAULT_WOE),
                }
            else:
                non_null = s.dropna()
                edges = np.unique(np.quantile(non_null, np.linspace(0, 1, self.bins + 1)))
                if len(edges) < 3:
                    edges = np.array([-np.inf, non_null.median(), np.inf])
                else:
                    edges[0], edges[-1] = -np.inf, np.inf

                labels_full = pd.Series(index=s.index, dtype="object")
                labels_full.loc[non_null.index] = pd.cut(non_null, bins=edges).astype(str)
                labels_full = labels_full.where(s.notna(), MISSING_LABEL)

                woe_tbl = _woe_table_from_counts(labels_full, t)
                woe_map = dict(zip(woe_tbl["bin"], woe_tbl["woe"]))
                self.feature_info[feat] = {
                    "type": "continuous",
                    "edges": edges,
                    "woe_map": woe_map,
                    "missing_woe": woe_map.get(MISSING_LABEL, DEFAULT_WOE),
                }
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for feat, info in self.feature_info.items():
            s = df[feat]
            if info["type"] == "categorical":
                labels = s.astype("object").where(s.notna(), MISSING_LABEL)
                out[feat] = labels.map(info["woe_map"]).fillna(DEFAULT_WOE)
            else:
                non_null = s.dropna()
                labels_full = pd.Series(index=s.index, dtype="object")
                if len(non_null) > 0:
                    labels_full.loc[non_null.index] = pd.cut(
                        non_null, bins=info["edges"]
                    ).astype(str)
                labels_full = labels_full.where(s.notna(), MISSING_LABEL)
                out[feat] = labels_full.map(info["woe_map"]).fillna(DEFAULT_WOE)
        return out

    def fit_transform(self, df: pd.DataFrame, features: list[str], target_col: str) -> pd.DataFrame:
        return self.fit(df, features, target_col).transform(df)
