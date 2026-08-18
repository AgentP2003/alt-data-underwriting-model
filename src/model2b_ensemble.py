"""Stage 3 — Model 2b: ensemble/stacking. A separate alternative-data-only XGBoost model, whose
score is blended with Model 1's (bureau-only) score via a logistic meta-learner.

Base learners are fit on TRAIN; the meta-learner is fit on VALID (using the base learners'
out-of-sample scores there, so it isn't just learning to trust whichever model memorized train
best); final numbers are reported on TEST, untouched by any fitting step. This keeps the whole
stack leakage-free with a simple two-way split-based design (as opposed to full k-fold OOF
stacking, which would be more standard for a production pipeline but is more machinery than this
portfolio project needs to make the point).

Run: python -m src.model2b_ensemble
"""
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

from . import config
from .metrics import gini_score, ks_statistic, psi
from .split import create_or_load_split

MODEL_NAME = "model2b_ensemble"


def get_alt_features() -> list[str]:
    manifest = pd.read_csv(config.OUTPUTS_TABLES / "feature_manifest.csv")
    return manifest.loc[manifest["bucket"] == "alternative", "feature"].tolist()


def load_data(features):
    df = pd.read_parquet(config.DATA_PROCESSED / "train_features.parquet")
    split = create_or_load_split()
    df = df.merge(split, on=config.ID_COL)
    for c in features:
        if df[c].dtype == "object" or str(df[c].dtype) == "str":
            df[c] = df[c].astype("category")
    return df


def train_alt_model(df, features):
    train_df, valid_df, test_df = (df[df["split"] == s] for s in ("train", "valid", "test"))

    dtrain = xgb.DMatrix(train_df[features], label=train_df[config.TARGET_COL], enable_categorical=True)
    dvalid = xgb.DMatrix(valid_df[features], label=valid_df[config.TARGET_COL], enable_categorical=True)
    dtest = xgb.DMatrix(test_df[features], label=test_df[config.TARGET_COL], enable_categorical=True)

    params = {
        "objective": "binary:logistic", "eval_metric": "auc", "max_depth": 5, "eta": 0.03,
        "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 20, "reg_lambda": 5.0,
        "tree_method": "hist", "seed": config.RANDOM_STATE,
    }
    booster = xgb.train(
        params, dtrain, num_boost_round=2000,
        evals=[(dtrain, "train"), (dvalid, "valid")],
        early_stopping_rounds=50, verbose_eval=100,
    )
    print(f"Alt-model best iteration: {booster.best_iteration}")

    preds = {}
    for name, d in [("train", dtrain), ("valid", dvalid), ("test", dtest)]:
        preds[name] = booster.predict(d, iteration_range=(0, booster.best_iteration + 1))
    return booster, preds


def train():
    alt_features = get_alt_features()
    print(f"Alt-only model features: {len(alt_features)}")
    df = load_data(alt_features)
    train_df, valid_df, test_df = (df[df["split"] == s] for s in ("train", "valid", "test"))

    alt_booster, alt_preds = train_alt_model(df, alt_features)

    m1_scores = pd.read_parquet(config.DATA_PROCESSED / "scores_model1_bureau_baseline.parquet")
    m1_by_split = {s: m1_scores[m1_scores["split"] == s].set_index(config.ID_COL)["score"] for s in ("train", "valid", "test")}

    ids = {"train": train_df[config.ID_COL], "valid": valid_df[config.ID_COL], "test": test_df[config.ID_COL]}
    y = {"train": train_df[config.TARGET_COL], "valid": valid_df[config.TARGET_COL], "test": test_df[config.TARGET_COL]}

    meta_X = {}
    for split in ("train", "valid", "test"):
        m1_aligned = m1_by_split[split].reindex(ids[split]).values
        meta_X[split] = np.column_stack([m1_aligned, alt_preds[split]])

    # fit meta-learner (logistic blend) on VALID base-learner scores, not train
    meta_lr = LogisticRegression(random_state=config.RANDOM_STATE)
    meta_lr.fit(meta_X["valid"], y["valid"])
    print(f"Meta-learner coefficients (model1_score, alt_score): {meta_lr.coef_[0]}, intercept={meta_lr.intercept_[0]:.4f}")

    scores = {}
    results = []
    for split in ("train", "valid", "test"):
        p = meta_lr.predict_proba(meta_X[split])[:, 1]
        scores[split] = pd.DataFrame({config.ID_COL: ids[split].values, "score": p, config.TARGET_COL: y[split].values})
        results.append({
            "model": MODEL_NAME, "split": split,
            "gini": gini_score(y[split], p), "ks": ks_statistic(y[split], p),
            "n": len(y[split]), "bad_rate": y[split].mean(),
        })
    psi_train_test = psi(scores["train"]["score"], scores["test"]["score"])
    for r in results:
        r["psi_vs_train"] = psi_train_test if r["split"] == "test" else np.nan
    results_df = pd.DataFrame(results)
    print(results_df)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    alt_booster.save_model(str(config.MODELS_DIR / f"{MODEL_NAME}_altmodel.json"))
    joblib.dump({"meta_lr": meta_lr, "alt_features": alt_features}, config.MODELS_DIR / f"{MODEL_NAME}_meta.joblib")

    all_scores = pd.concat(scores.values(), keys=scores.keys(), names=["split"]).reset_index(level=0)
    all_scores.to_parquet(config.DATA_PROCESSED / f"scores_{MODEL_NAME}.parquet", index=False)

    # also persist the standalone alt-model's own scores (needed for Stage 3 "alt-only" comparison)
    alt_scores = pd.concat(
        [pd.DataFrame({config.ID_COL: ids[s].values, "score": alt_preds[s], config.TARGET_COL: y[s].values})
         for s in ("train", "valid", "test")],
        keys=("train", "valid", "test"), names=["split"],
    ).reset_index(level=0)
    alt_scores.to_parquet(config.DATA_PROCESSED / "scores_altdata_only.parquet", index=False)

    return results_df, all_scores


if __name__ == "__main__":
    train()
