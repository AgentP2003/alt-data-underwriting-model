"""Standard credit-risk model validation metrics: Gini, KS, PSI."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def gini_score(y_true, y_score) -> float:
    auc = roc_auc_score(y_true, y_score)
    return 2 * auc - 1


def ks_statistic(y_true, y_score) -> float:
    """Max separation between cumulative TPR and FPR across thresholds (KS scorecard stat)."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(np.abs(tpr - fpr)))


def psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Population Stability Index between two score/feature distributions.

    Bucket edges are derived from `expected` (the reference/baseline population, e.g. train)
    using quantiles, then both distributions are binned into those same fixed edges.
    Interpretation: <0.10 stable, 0.10-0.25 moderate shift (monitor), >0.25 significant shift.
    """
    expected = pd.Series(expected).dropna()
    actual = pd.Series(actual).dropna()

    quantiles = np.linspace(0, 1, buckets + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    edges[0], edges[-1] = -np.inf, np.inf
    if len(edges) < 3:
        return 0.0  # degenerate feature (near-constant), nothing meaningful to compare

    expected_counts = pd.cut(expected, bins=edges).value_counts(sort=False)
    actual_counts = pd.cut(actual, bins=edges).value_counts(sort=False)

    expected_pct = (expected_counts / expected_counts.sum()).clip(lower=1e-4)
    actual_pct = (actual_counts / actual_counts.sum()).clip(lower=1e-4)

    return float(((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)).sum())


def psi_bucket_table(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> pd.DataFrame:
    """Per-bucket PSI breakdown, for reporting/plotting."""
    expected = pd.Series(expected).dropna()
    actual = pd.Series(actual).dropna()

    quantiles = np.linspace(0, 1, buckets + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    edges[0], edges[-1] = -np.inf, np.inf

    expected_counts = pd.cut(expected, bins=edges).value_counts(sort=False)
    actual_counts = pd.cut(actual, bins=edges).value_counts(sort=False)

    expected_pct = (expected_counts / expected_counts.sum()).clip(lower=1e-4)
    actual_pct = (actual_counts / actual_counts.sum()).clip(lower=1e-4)

    tbl = pd.DataFrame({
        "bucket": expected_pct.index.astype(str),
        "expected_pct": expected_pct.values,
        "actual_pct": actual_pct.values,
    })
    tbl["psi_contribution"] = (tbl["actual_pct"] - tbl["expected_pct"]) * np.log(
        tbl["actual_pct"] / tbl["expected_pct"]
    )
    return tbl


def psi_categorical(expected: pd.Series, actual: pd.Series) -> float:
    """PSI for a categorical/discrete feature, aligned on the union of categories seen in either."""
    expected = expected.astype("object").fillna("Missing")
    actual = actual.astype("object").fillna("Missing")

    categories = sorted(set(expected.unique()) | set(actual.unique()), key=str)
    expected_pct = expected.value_counts(normalize=True).reindex(categories).fillna(0).clip(lower=1e-4)
    actual_pct = actual.value_counts(normalize=True).reindex(categories).fillna(0).clip(lower=1e-4)

    return float(((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)).sum())


def strength_label_psi(value: float) -> str:
    if value < 0.10:
        return "stable"
    if value < 0.25:
        return "moderate shift (monitor)"
    return "significant shift (investigate/retrain)"
