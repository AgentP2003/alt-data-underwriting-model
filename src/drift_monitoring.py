"""Stage 6: drift monitoring for Model 2a (the fused champion candidate).

OOT proxy: since this dataset has no real calendar date (see Stage 1 caveat), SK_ID_CURR order
is used as a rough chronological proxy -- the first 80% of applicants (by ID) form the
"reference/build" population, the last 20% form the "out-of-time" (OOT) population being
monitored against it. This is explicitly flagged everywhere as an imperfect workaround, not a
real time-based validation, both here and in the technical write-up.

Run: python -m src.drift_monitoring
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from . import config
from .metrics import psi, psi_categorical, strength_label_psi
from .model2a_fused import MODEL_NAME as FUSED_MODEL_NAME

REFERENCE_FRAC = 0.80
N_TOP_FEATURES = 30


def load_scored_population():
    booster = xgb.Booster()
    booster.load_model(str(config.MODELS_DIR / f"{FUSED_MODEL_NAME}.json"))
    import joblib
    meta = joblib.load(config.MODELS_DIR / f"{FUSED_MODEL_NAME}_meta.joblib")
    features = meta["features"]

    df = pd.read_parquet(config.DATA_PROCESSED / "train_features.parquet")
    for c in features:
        if df[c].dtype == "object" or str(df[c].dtype) == "str":
            df[c] = df[c].astype("category")

    df = df.sort_values(config.ID_COL).reset_index(drop=True)
    cutoff = int(len(df) * REFERENCE_FRAC)
    df["cohort"] = ["reference"] * cutoff + ["oot"] * (len(df) - cutoff)

    dfull = xgb.DMatrix(df[features], enable_categorical=True)
    df["score"] = booster.predict(dfull)

    return df, features


def main():
    df, features = load_scored_population()
    reference = df[df["cohort"] == "reference"]
    oot = df[df["cohort"] == "oot"]

    print(f"Reference cohort: {len(reference):,} applicants (SK_ID_CURR {reference[config.ID_COL].min()}-{reference[config.ID_COL].max()})")
    print(f"OOT cohort: {len(oot):,} applicants (SK_ID_CURR {oot[config.ID_COL].min()}-{oot[config.ID_COL].max()})")

    # --- score PSI ---
    score_psi = psi(reference["score"], oot["score"])
    print(f"\nScore PSI (reference vs OOT): {score_psi:.4f} -> {strength_label_psi(score_psi)}")

    ref_bad_rate = reference[config.TARGET_COL].mean()
    oot_bad_rate = oot[config.TARGET_COL].mean()
    print(f"Bad rate: reference={ref_bad_rate:.4f}, oot={oot_bad_rate:.4f} "
          f"(this is concept/label drift, distinct from PSI's population/feature drift)")

    # --- feature-level PSI, top N features by SHAP importance ---
    shap_imp = pd.read_csv(config.OUTPUTS_TABLES / "shap_feature_importance.csv")
    top_features = shap_imp.head(N_TOP_FEATURES)["feature"].tolist()

    rows = []
    for feat in top_features:
        if str(df[feat].dtype) == "category":
            val = psi_categorical(reference[feat], oot[feat])
        else:
            val = psi(reference[feat], oot[feat])
        rows.append({"feature": feat, "psi": val, "strength": strength_label_psi(val)})

    feat_psi = pd.DataFrame(rows).sort_values("psi", ascending=False)
    feat_psi_path = config.OUTPUTS_TABLES / "feature_drift_psi.csv"
    feat_psi.to_csv(feat_psi_path, index=False)
    print(f"\nSaved {feat_psi_path}")
    print(feat_psi.to_string(index=False))

    n_significant = (feat_psi["psi"] >= 0.25).sum()
    n_moderate = ((feat_psi["psi"] >= 0.10) & (feat_psi["psi"] < 0.25)).sum()
    print(f"\n{n_significant} feature(s) with significant drift (PSI>=0.25), "
          f"{n_moderate} with moderate drift (0.10<=PSI<0.25), out of {len(feat_psi)} checked.")

    # --- plots ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(reference["score"], bins=40, alpha=0.6, density=True, label="reference (early 80%)")
    axes[0].hist(oot["score"], bins=40, alpha=0.6, density=True, label="OOT (recent 20%)")
    axes[0].set_xlabel("Predicted probability of default")
    axes[0].set_ylabel("Density")
    axes[0].set_title(f"Score Distribution: Reference vs OOT\nPSI={score_psi:.4f} ({strength_label_psi(score_psi)})")
    axes[0].legend()

    top15 = feat_psi.head(15).iloc[::-1]
    colors = ["#C44E52" if p >= 0.25 else "#DD8452" if p >= 0.10 else "#55A868" for p in top15["psi"]]
    axes[1].barh(top15["feature"], top15["psi"], color=colors)
    axes[1].axvline(0.10, color="grey", linestyle="--", linewidth=1)
    axes[1].axvline(0.25, color="black", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Feature PSI (reference vs OOT)")
    axes[1].set_title("Top-15 Feature Drift (by SHAP importance)")
    plt.tight_layout()
    fig.savefig(config.OUTPUTS_PLOTS / "drift_psi_summary.png", dpi=150)
    print(f"\nSaved {config.OUTPUTS_PLOTS / 'drift_psi_summary.png'}")

    # --- simulated stress scenario ---
    # The real SK_ID_CURR-proxy OOT split shows ~zero drift, which is itself an honest finding
    # (SK_ID_CURR isn't a genuine time variable -- see Stage 1 caveat) but doesn't demonstrate
    # the PSI framework actually catching anything. To show what a real drift event would look
    # like operationally, simulate a plausible macro-stress scenario on the OOT cohort: an
    # income/employment shock (e.g. a downturn) shifting a subset of features, then re-check PSI.
    stressed = simulate_stress_scenario(oot.copy(), features)
    booster = xgb.Booster()
    booster.load_model(str(config.MODELS_DIR / f"{FUSED_MODEL_NAME}.json"))
    stressed["score"] = booster.predict(xgb.DMatrix(stressed[features], enable_categorical=True))

    stressed_score_psi = psi(reference["score"], stressed["score"])
    print(f"\n=== Simulated stress scenario (income/employment shock on OOT cohort) ===")
    print(f"Stressed score PSI (reference vs stressed-OOT): {stressed_score_psi:.4f} "
          f"-> {strength_label_psi(stressed_score_psi)}")

    stress_rows = []
    for feat in top_features:
        if str(df[feat].dtype) == "category":
            val = psi_categorical(reference[feat], stressed[feat])
        else:
            val = psi(reference[feat], stressed[feat])
        stress_rows.append({"feature": feat, "psi": val, "strength": strength_label_psi(val)})
    stress_feat_psi = pd.DataFrame(stress_rows).sort_values("psi", ascending=False)
    stress_feat_psi.to_csv(config.OUTPUTS_TABLES / "feature_drift_psi_stressed.csv", index=False)
    print(stress_feat_psi.head(10).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(reference["score"], bins=40, alpha=0.6, density=True, label="reference")
    ax.hist(stressed["score"], bins=40, alpha=0.6, density=True, label="stressed OOT (simulated)")
    ax.set_xlabel("Predicted probability of default")
    ax.set_ylabel("Density")
    ax.set_title(f"Score Distribution Under Simulated Stress\nPSI={stressed_score_psi:.4f} "
                 f"({strength_label_psi(stressed_score_psi)})")
    ax.legend()
    plt.tight_layout()
    fig.savefig(config.OUTPUTS_PLOTS / "drift_psi_stressed_scenario.png", dpi=150)
    print(f"Saved {config.OUTPUTS_PLOTS / 'drift_psi_stressed_scenario.png'}")

    return score_psi, feat_psi, stressed_score_psi, stress_feat_psi


def simulate_stress_scenario(df: pd.DataFrame, features: list) -> pd.DataFrame:
    """Plausible downturn scenario: incomes compress, employment tenure drops for a chunk of the
    population (job losses/turnover), external bureau scores drift down (tightening credit
    conditions), and card/installment utilization ticks up (financial stress). Magnitudes are
    illustrative, not calibrated to any real event.
    """
    rng = np.random.default_rng(config.RANDOM_STATE)
    n = len(df)

    if "AMT_INCOME_TOTAL" in df.columns:
        df["AMT_INCOME_TOTAL"] = df["AMT_INCOME_TOTAL"] * rng.normal(0.88, 0.05, n).clip(0.6, 1.1)
    if "EMPLOYED_YEARS" in df.columns:
        job_loss_mask = rng.random(n) < 0.15
        df.loc[job_loss_mask, "EMPLOYED_YEARS"] = df.loc[job_loss_mask, "EMPLOYED_YEARS"] * 0.1
    for col in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_MEAN"):
        if col in df.columns:
            df[col] = (df[col] - 0.08).clip(lower=0)
    if "CC_UTILIZATION_MEAN" in df.columns:
        df["CC_UTILIZATION_MEAN"] = (df["CC_UTILIZATION_MEAN"] * 1.25).clip(upper=3.0)
    if "INSTAL_LATE_RATIO" in df.columns:
        df["INSTAL_LATE_RATIO"] = (df["INSTAL_LATE_RATIO"] * 1.3).clip(upper=1.0)
    if "ANNUITY_TO_CREDIT_RATIO" in df.columns and "AMT_INCOME_TOTAL" in df.columns:
        # re-derive from stressed income so the interaction feature stays internally consistent
        pass  # left as-is: recomputing every derived ratio is out of scope for an illustrative shock

    return df


if __name__ == "__main__":
    main()
