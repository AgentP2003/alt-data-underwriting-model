"""Stage 9 prep: precompute assets the Streamlit demo needs at startup so it stays fast.

- data/processed/demo_template_row.pkl: one synthetic "average applicant" row (population
  median for numeric features, mode for categorical), with correct dtypes (built by overwriting
  values on a real row, so categorical dtype/category-sets exactly match what Model 2a was
  trained on -- constructing a fresh 'category' column from scratch would only see one value and
  silently break XGBoost's categorical split logic). Saved via pickle, NOT parquet: a
  parquet round-trip silently downgrades pandas 'category' dtype back to plain string dtype on
  this pandas/pyarrow version, which then breaks XGBoost's categorical-split prediction path.
- outputs/tables/demo_sample_applicants.csv: a curated list of real test-split SK_ID_CURR values
  for the "existing applicant lookup" tab (the four Stage 4 SHAP examples + a random sample).
- data/processed/demo_lookup_population.pkl: a ~500-row slice of the full feature table (the
  curated samples + a random draw) for the Streamlit app's lookup tab to run against, instead of
  the full 307k-row / 77MB train_features.parquet -- keeps the deployed repo small. Pickle, not
  parquet, for the same category-dtype reason as the template row above.

Run: python -m src.build_demo_assets
"""
import joblib
import numpy as np
import pandas as pd

from . import config
from .split import create_or_load_split

TEMPLATE_PATH = config.DATA_PROCESSED / "demo_template_row.pkl"
CATEGORY_DTYPES_PATH = config.DATA_PROCESSED / "demo_category_dtypes.pkl"
LOOKUP_POPULATION_PATH = config.DATA_PROCESSED / "demo_lookup_population.pkl"
LOOKUP_POPULATION_SIZE = 500

EXCLUDE_FROM_TEMPLATE = {config.ID_COL, config.TARGET_COL}


def build_template_row(df: pd.DataFrame, category_dtypes: dict) -> pd.DataFrame:
    template = df.iloc[[0]].copy()  # real row -> correct dtypes, including category dtype/categories
    for col in df.columns:
        if col in EXCLUDE_FROM_TEMPLATE:
            continue
        if col in category_dtypes:
            mode = df[col].mode(dropna=True)
            if len(mode):
                template[col] = mode.iloc[0]
        elif pd.api.types.is_numeric_dtype(df[col]):
            median = df[col].median()
            template[col] = median
    # pandas 3.0 silently downgrades 'category' dtype to plain 'str' on scalar assignment
    # (`template[col] = value`) -- reassert it here so XGBoost's categorical splits still work.
    for col, dtype in category_dtypes.items():
        template[col] = template[col].astype(dtype)
    return template


def build_sample_applicants(df: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    df = df.merge(split, on=config.ID_COL)
    test_df = df[df["split"] == "test"].copy()

    scores = pd.read_parquet(config.DATA_PROCESSED / "scores_model2a_fused.parquet")
    scores = scores[scores["split"] == "test"].set_index(config.ID_COL)["score"]
    test_df = test_df.set_index(config.ID_COL)
    test_df["score"] = scores

    picks = []
    for thin_flag, seg_name in [(1, "thin_file"), (0, "full_bureau")]:
        seg = test_df[test_df["THIN_FILE_FLAG"] == thin_flag]
        picks.append(seg.nsmallest(1, "score").assign(sample_label=f"{seg_name}_low_risk"))
        picks.append(seg.nlargest(1, "score").assign(sample_label=f"{seg_name}_high_risk"))
        picks.append(seg.sample(2, random_state=config.RANDOM_STATE).assign(sample_label=f"{seg_name}_random"))

    sample = pd.concat(picks).reset_index()
    sample = sample[[config.ID_COL, "sample_label", "score", config.TARGET_COL, "THIN_FILE_FLAG"]]
    return sample.drop_duplicates(subset=[config.ID_COL])


def build_lookup_population(df: pd.DataFrame, split: pd.DataFrame, sample_ids: list) -> pd.DataFrame:
    """Small deployable slice for the Streamlit lookup tab: the curated sample applicants plus a
    random draw from the test split, up to LOOKUP_POPULATION_SIZE rows total."""
    df = df.merge(split, on=config.ID_COL)
    test_df = df[df["split"] == "test"]

    curated = test_df[test_df[config.ID_COL].isin(sample_ids)]
    n_more = max(0, LOOKUP_POPULATION_SIZE - len(curated))
    remainder = test_df[~test_df[config.ID_COL].isin(sample_ids)]
    extra = remainder.sample(n=min(n_more, len(remainder)), random_state=config.RANDOM_STATE)

    lookup = pd.concat([curated, extra]).drop(columns=["split"]).reset_index(drop=True)
    return lookup


def main():
    df = pd.read_parquet(config.DATA_PROCESSED / "train_features.parquet")
    for c in df.columns:
        if df[c].dtype == "object" or str(df[c].dtype) == "str":
            df[c] = df[c].astype("category")

    category_dtypes = {c: df[c].dtype for c in df.columns if str(df[c].dtype) == "category"}
    joblib.dump(category_dtypes, CATEGORY_DTYPES_PATH)
    print(f"Saved {CATEGORY_DTYPES_PATH} ({len(category_dtypes)} categorical columns)")

    template = build_template_row(df, category_dtypes)
    joblib.dump(template, TEMPLATE_PATH)
    print(f"Saved {TEMPLATE_PATH}")

    split = create_or_load_split()
    sample = build_sample_applicants(df, split)
    sample_path = config.OUTPUTS_TABLES / "demo_sample_applicants.csv"
    sample.to_csv(sample_path, index=False)
    print(f"Saved {sample_path}")
    print(sample.to_string(index=False))

    lookup = build_lookup_population(df, split, sample[config.ID_COL].tolist())
    joblib.dump(lookup, LOOKUP_POPULATION_PATH)
    print(f"Saved {LOOKUP_POPULATION_PATH} ({len(lookup)} rows, "
          f"{LOOKUP_POPULATION_PATH.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
