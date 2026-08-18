"""Feature selection for Model 1 (bureau-only WOE logistic scorecard).

Dedupes near-identical feature families (raw days vs. rescaled years, the housing/building
AVG/MODE/MEDI triplets that Home Credit provides for the same underlying field, and the
EXT_SOURCE composite vs. its three components) before ranking by IV, so the scorecard stays
genuinely interpretable rather than padded with redundant coefficients.
"""
import re

import pandas as pd

# feature -> the feature that supersedes it (dropped in favor of the better/cleaner version)
MANUAL_DUPLICATES = {
    "DAYS_BIRTH": "AGE_YEARS",
    "DAYS_EMPLOYED": "EMPLOYED_YEARS",
    "EXT_SOURCE_MEAN": None,  # composite of EXT_SOURCE_1/2/3 — drop, keep components individually
    "EXT_SOURCE_STD": None,
}

# Home Credit provides AVG/MODE/MEDI as three near-identical normalized stats for the same
# underlying building/apartment field — keep only the _AVG variant.
_TRIPLET_SUFFIX_RE = re.compile(r"_(AVG|MODE|MEDI)$")


def select_model1_features(iv_table: pd.DataFrame, min_iv: float = 0.03) -> list[str]:
    """iv_table must have columns [feature, iv, bucket] and only core/bureau rows."""
    candidates = iv_table[iv_table["iv"] >= min_iv].copy()

    # drop manual duplicates
    candidates = candidates[~candidates["feature"].isin(
        [f for f, keep in MANUAL_DUPLICATES.items()]
    )]

    # dedupe AVG/MODE/MEDI triplets, keep _AVG if present in the candidate set at all,
    # else keep whichever variant is present (by highest IV)
    base_names = candidates["feature"].apply(
        lambda f: _TRIPLET_SUFFIX_RE.sub("", f) if _TRIPLET_SUFFIX_RE.search(f) else f
    )
    candidates = candidates.assign(_base=base_names)

    keep_rows = []
    for base, grp in candidates.groupby("_base"):
        if len(grp) == 1:
            keep_rows.append(grp.iloc[0])
            continue
        avg_variant = grp[grp["feature"].str.endswith("_AVG")]
        keep_rows.append(avg_variant.iloc[0] if len(avg_variant) else grp.sort_values("iv", ascending=False).iloc[0])

    deduped = pd.DataFrame(keep_rows).sort_values("iv", ascending=False)
    return deduped["feature"].tolist()
