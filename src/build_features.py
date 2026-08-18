"""Stage 2 orchestrator: build the full bureau + alternative-data feature table.

Produces, per SK_ID_CURR:
  - data/processed/train_features.parquet  (application_train + all engineered features)
  - data/processed/test_features.parquet   (application_test + all engineered features, no TARGET)
  - outputs/tables/feature_manifest.csv    (every engineered feature tagged bureau/alternative/core)

Run: python -m src.build_features
"""
import numpy as np
import pandas as pd

from . import config
from .cleaning import clean_application
from .features_application import build_application_features
from .features_bureau import build_bureau_features
from .features_credit_card import build_credit_card_features
from .features_installments import build_installments_features
from .features_pos_cash import build_pos_cash_features
from .features_previous_application import build_previous_application_features

APPLICATION_RAW_ID_COLS = {"SK_ID_CURR"}


def _load_application(split: str) -> pd.DataFrame:
    fname = "application_train.csv" if split == "train" else "application_test.csv"
    return pd.read_csv(config.DATA_RAW / fname)


def _tag_columns(columns, prefix, bucket, manifest):
    for c in columns:
        if c == config.ID_COL:
            continue
        manifest.append({"feature": c, "source_table": prefix, "bucket": bucket})


def build_all_features():
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    config.OUTPUTS_TABLES.mkdir(parents=True, exist_ok=True)

    print("Building bureau features...")
    bureau_feat = build_bureau_features()
    print(f"  bureau_feat: {bureau_feat.shape}")

    print("Building previous_application features...")
    prev_feat = build_previous_application_features()
    print(f"  prev_feat: {prev_feat.shape}")

    print("Building installments features...")
    instal_feat = build_installments_features()
    print(f"  instal_feat: {instal_feat.shape}")

    print("Building credit_card features...")
    cc_feat = build_credit_card_features()
    print(f"  cc_feat: {cc_feat.shape}")

    print("Building POS_CASH features...")
    pos_feat = build_pos_cash_features()
    print(f"  pos_feat: {pos_feat.shape}")

    manifest = []
    _tag_columns(bureau_feat.columns, "bureau.csv/bureau_balance.csv", "bureau", manifest)
    _tag_columns(prev_feat.columns, "previous_application.csv", "alternative", manifest)
    _tag_columns(instal_feat.columns, "installments_payments.csv", "alternative", manifest)
    _tag_columns(cc_feat.columns, "credit_card_balance.csv", "alternative", manifest)
    _tag_columns(pos_feat.columns, "POS_CASH_balance.csv", "alternative", manifest)

    for split in ("train", "test"):
        print(f"\n=== {split} ===")
        app = _load_application(split)
        app = clean_application(app)
        app = build_application_features(app)
        n_before = len(app)

        core_cols_added = set(app.columns) - APPLICATION_RAW_ID_COLS
        if split == "train":
            _tag_columns(core_cols_added, "application_train.csv (raw + engineered)", "core", manifest)

        df = app.merge(bureau_feat, on=config.ID_COL, how="left")
        df = df.merge(prev_feat, on=config.ID_COL, how="left")
        df = df.merge(instal_feat, on=config.ID_COL, how="left")
        df = df.merge(cc_feat, on=config.ID_COL, how="left")
        df = df.merge(pos_feat, on=config.ID_COL, how="left")
        assert len(df) == n_before, "merge changed row count — join key not unique somewhere"

        # Thin-file segment flag (proposed in Stage 3): no bureau records at all.
        df["THIN_FILE_FLAG"] = df["BUREAU_LOAN_COUNT"].isna().astype("int8")

        # Alternative-data coverage flags: did this applicant have ANY history in each
        # alternative table? (0 rows -> NaN after left-merge aggregation)
        df["HAS_PREV_APP_HISTORY"] = df["PREV_APP_COUNT"].notna().astype("int8")
        df["HAS_INSTALLMENT_HISTORY"] = df["INSTAL_COUNT"].notna().astype("int8")
        df["HAS_CC_HISTORY"] = df["CC_MONTHS_COUNT"].notna().astype("int8")
        df["HAS_POS_HISTORY"] = df["POS_MONTHS_COUNT"].notna().astype("int8")

        out_path = config.DATA_PROCESSED / f"{split}_features.parquet"
        df.to_parquet(out_path, index=False)
        print(f"  saved {out_path} shape={df.shape}")

    manifest_df = pd.DataFrame(manifest).drop_duplicates(subset=["feature"]).sort_values(
        ["bucket", "source_table", "feature"]
    )
    manifest_path = config.OUTPUTS_TABLES / "feature_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    print(f"\nSaved feature manifest ({len(manifest_df)} features) -> {manifest_path}")
    print(manifest_df["bucket"].value_counts())


if __name__ == "__main__":
    build_all_features()
