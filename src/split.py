"""Stage 3: train/validation/test split for model building (separate from the Stage 6 OOT split).

70/15/15 stratified by TARGET, fixed random_state so every stage references the same split.
Saved once to data/processed/split_assignment.parquet as (SK_ID_CURR, split).
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

SPLIT_PATH = config.DATA_PROCESSED / "split_assignment.parquet"


def create_or_load_split(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return a DataFrame with columns [SK_ID_CURR, split] where split in {train,valid,test}."""
    if SPLIT_PATH.exists():
        return pd.read_parquet(SPLIT_PATH)

    if df is None:
        df = pd.read_parquet(config.DATA_PROCESSED / "train_features.parquet",
                              columns=[config.ID_COL, config.TARGET_COL])

    train_ids, temp_ids, train_y, temp_y = train_test_split(
        df[config.ID_COL], df[config.TARGET_COL],
        test_size=0.30, stratify=df[config.TARGET_COL], random_state=config.RANDOM_STATE,
    )
    valid_ids, test_ids, _, _ = train_test_split(
        temp_ids, temp_y, test_size=0.50, stratify=temp_y, random_state=config.RANDOM_STATE,
    )

    split = pd.concat([
        pd.DataFrame({"SK_ID_CURR": train_ids, "split": "train"}),
        pd.DataFrame({"SK_ID_CURR": valid_ids, "split": "valid"}),
        pd.DataFrame({"SK_ID_CURR": test_ids, "split": "test"}),
    ]).reset_index(drop=True)

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    split.to_parquet(SPLIT_PATH, index=False)
    return split


if __name__ == "__main__":
    df = pd.read_parquet(config.DATA_PROCESSED / "train_features.parquet",
                          columns=[config.ID_COL, config.TARGET_COL])
    split = create_or_load_split(df)
    merged = df.merge(split, on=config.ID_COL)
    print(merged.groupby("split")[config.TARGET_COL].agg(["count", "mean"]))
