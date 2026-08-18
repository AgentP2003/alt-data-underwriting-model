"""Stage 3 — ablation: Model 1c = XGBoost on the SAME bureau+core feature set as Model 1.

Not one of the brief's three named models — added so the Model 2a comparison isolates the value
of *adding alternative data* from the value of *switching model class* (logistic -> tree). Without
this, "fused XGBoost beats WOE-logistic" conflates two different effects.

Run: python -m src.model1c_bureau_xgb
"""
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from . import config
from .metrics import gini_score, ks_statistic, psi
from .model1_bureau_baseline import get_model1_features
from .split import create_or_load_split

MODEL_NAME = "model1c_bureau_xgb"


def load_data(features):
    df = pd.read_parquet(config.DATA_PROCESSED / "train_features.parquet")
    split = create_or_load_split()
    df = df.merge(split, on=config.ID_COL)
    for c in features:
        if df[c].dtype == "object" or str(df[c].dtype) == "str":
            df[c] = df[c].astype("category")
    return df


def train():
    features = get_model1_features()  # same 37 bureau+core features as Model 1
    df = load_data(features)
    print(f"Model 1c features (same as Model 1): {len(features)}")

    train_df = df[df["split"] == "train"]
    valid_df = df[df["split"] == "valid"]
    test_df = df[df["split"] == "test"]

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
    print(f"Best iteration: {booster.best_iteration}")

    scores = {}
    results = []
    for name, d, dsub in [("train", dtrain, train_df), ("valid", dvalid, valid_df), ("test", dtest, test_df)]:
        p = booster.predict(d, iteration_range=(0, booster.best_iteration + 1))
        y = dsub[config.TARGET_COL]
        scores[name] = pd.DataFrame({config.ID_COL: dsub[config.ID_COL].values, "score": p, config.TARGET_COL: y.values})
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

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(config.MODELS_DIR / f"{MODEL_NAME}.json"))
    joblib.dump({"features": features}, config.MODELS_DIR / f"{MODEL_NAME}_meta.joblib")

    all_scores = pd.concat(scores.values(), keys=scores.keys(), names=["split"]).reset_index(level=0)
    all_scores.to_parquet(config.DATA_PROCESSED / f"scores_{MODEL_NAME}.parquet", index=False)

    return results_df, all_scores, booster


if __name__ == "__main__":
    train()
