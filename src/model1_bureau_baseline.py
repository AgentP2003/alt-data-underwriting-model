"""Stage 3 — Model 1: bureau-only WOE-binned logistic regression baseline.

The "traditional" underwriting model: interpretable, regulator-friendly, only uses bureau +
core application fields (per Stage 1 framing, EXT_SOURCE_* counts as core/bureau-adjacent).

Run: python -m src.model1_bureau_baseline
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import config
from .feature_selection import select_model1_features
from .metrics import gini_score, ks_statistic, psi
from .split import create_or_load_split
from .woe_encoder import WOEEncoder

MODEL_NAME = "model1_bureau_baseline"


def load_data():
    df = pd.read_parquet(config.DATA_PROCESSED / "train_features.parquet")
    split = create_or_load_split()
    df = df.merge(split, on=config.ID_COL)
    return df


def get_model1_features() -> list[str]:
    iv = pd.read_csv(config.OUTPUTS_TABLES / "woe_iv_summary.csv")
    cand = iv[iv["bucket"].isin(["core", "bureau"])]
    return select_model1_features(cand, min_iv=0.03)


def train():
    df = load_data()
    features = get_model1_features()
    print(f"Model 1 features ({len(features)}): {features}")

    train_df = df[df["split"] == "train"]
    valid_df = df[df["split"] == "valid"]
    test_df = df[df["split"] == "test"]

    encoder = WOEEncoder(bins=10)
    X_train = encoder.fit_transform(train_df, features, config.TARGET_COL)
    X_valid = encoder.transform(valid_df)
    X_test = encoder.transform(test_df)

    y_train, y_valid, y_test = train_df[config.TARGET_COL], valid_df[config.TARGET_COL], test_df[config.TARGET_COL]

    clf = LogisticRegression(C=0.1, max_iter=1000, random_state=config.RANDOM_STATE)
    clf.fit(X_train, y_train)

    scores = {}
    results = []
    for name, X, y, ids in [
        ("train", X_train, y_train, train_df[config.ID_COL]),
        ("valid", X_valid, y_valid, valid_df[config.ID_COL]),
        ("test", X_test, y_test, test_df[config.ID_COL]),
    ]:
        p = clf.predict_proba(X)[:, 1]
        scores[name] = pd.DataFrame({config.ID_COL: ids.values, "score": p, config.TARGET_COL: y.values})
        results.append({
            "model": MODEL_NAME, "split": name,
            "gini": gini_score(y, p), "ks": ks_statistic(y, p),
            "n": len(y), "bad_rate": y.mean(),
        })

    psi_train_test = psi(scores["train"]["score"], scores["test"]["score"])
    for r in results:
        r["psi_vs_train"] = psi_train_test if r["split"] == "test" else np.nan

    results_df = pd.DataFrame(results)
    print(results_df)

    # persist model artifacts
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"clf": clf, "encoder": encoder, "features": features}, config.MODELS_DIR / f"{MODEL_NAME}.joblib")

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    all_scores = pd.concat(scores.values(), keys=scores.keys(), names=["split"]).reset_index(level=0)
    all_scores.to_parquet(config.DATA_PROCESSED / f"scores_{MODEL_NAME}.parquet", index=False)

    # coefficient table (scorecard-style: feature, coefficient, IV) for interpretability
    coef_df = pd.DataFrame({"feature": features, "coefficient": clf.coef_[0]}).sort_values(
        "coefficient", ascending=False
    )
    coef_df.to_csv(config.OUTPUTS_TABLES / f"{MODEL_NAME}_coefficients.csv", index=False)

    return results_df, all_scores


if __name__ == "__main__":
    train()
