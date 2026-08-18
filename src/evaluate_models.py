"""Stage 3 — consolidate all model scores: overall comparison table + thin-file segment lift.

Run: python -m src.evaluate_models
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from . import config
from .metrics import gini_score, ks_statistic, psi

MODEL_SCORE_FILES = {
    "Model 1: Bureau-only (WOE logistic)": "scores_model1_bureau_baseline.parquet",
    "Model 1c: Bureau-only (XGBoost, ablation)": "scores_model1c_bureau_xgb.parquet",
    "Alt-data only (XGBoost)": "scores_altdata_only.parquet",
    "Model 2a: Fused (XGBoost, bureau+alt+core)": "scores_model2a_fused.parquet",
    "Model 2b: Ensemble (Model1 + Alt, stacked)": "scores_model2b_ensemble.parquet",
}


def load_segment_flags():
    df = pd.read_parquet(config.DATA_PROCESSED / "train_features.parquet",
                          columns=[config.ID_COL, "THIN_FILE_FLAG"])
    return df.set_index(config.ID_COL)["THIN_FILE_FLAG"]


def main():
    thin_file = load_segment_flags()

    overall_rows = []
    segment_rows = []
    all_scores = {}

    for model_name, fname in MODEL_SCORE_FILES.items():
        path = config.DATA_PROCESSED / fname
        scores = pd.read_parquet(path)
        scores["THIN_FILE_FLAG"] = scores[config.ID_COL].map(thin_file)
        all_scores[model_name] = scores

        for split in ("train", "valid", "test"):
            sub = scores[scores["split"] == split]
            y, p = sub[config.TARGET_COL], sub["score"]
            overall_rows.append({
                "model": model_name, "split": split, "n": len(sub), "bad_rate": y.mean(),
                "gini": gini_score(y, p), "ks": ks_statistic(y, p),
            })

        test = scores[scores["split"] == "test"]
        train = scores[scores["split"] == "train"]
        for seg_name, seg_flag in [("thin_file", 1), ("full_bureau", 0)]:
            seg_test = test[test["THIN_FILE_FLAG"] == seg_flag]
            seg_train = train[train["THIN_FILE_FLAG"] == seg_flag]
            if len(seg_test) < 50 or seg_test[config.TARGET_COL].nunique() < 2:
                continue
            segment_rows.append({
                "model": model_name, "segment": seg_name, "n": len(seg_test),
                "bad_rate": seg_test[config.TARGET_COL].mean(),
                "gini": gini_score(seg_test[config.TARGET_COL], seg_test["score"]),
                "ks": ks_statistic(seg_test[config.TARGET_COL], seg_test["score"]),
            })

    overall_df = pd.DataFrame(overall_rows)
    segment_df = pd.DataFrame(segment_rows)

    overall_path = config.OUTPUTS_TABLES / "model_comparison.csv"
    segment_path = config.OUTPUTS_TABLES / "segment_lift.csv"
    overall_df.to_csv(overall_path, index=False)
    segment_df.to_csv(segment_path, index=False)

    print("=== Overall model comparison (test split) ===")
    print(overall_df[overall_df["split"] == "test"].sort_values("gini", ascending=False).to_string(index=False))
    print(f"\nSaved {overall_path}")

    print("\n=== Segment lift (test split, thin-file vs full-bureau) ===")
    print(segment_df.sort_values(["segment", "gini"], ascending=[True, False]).to_string(index=False))
    print(f"Saved {segment_path}")

    n_thin = (thin_file == 1).sum()
    print(f"\nThin-file population: {n_thin:,} / {len(thin_file):,} ({n_thin/len(thin_file):.1%})")

    # --- plot: Gini by model, test split ---
    test_df = overall_df[overall_df["split"] == "test"].sort_values("gini")
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#4C72B0" if "Model 1" in m or "Bureau-only" in m else
              "#55A868" if "Alt-data" in m else "#C44E52" for m in test_df["model"]]
    ax.barh(test_df["model"], test_df["gini"], color=colors)
    for i, (v, m) in enumerate(zip(test_df["gini"], test_df["model"])):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlabel("Gini (test split)")
    ax.set_title("Model Comparison — Test-Set Gini")
    plt.tight_layout()
    fig.savefig(config.OUTPUTS_PLOTS / "model_comparison_gini.png", dpi=150)
    print(f"\nSaved {config.OUTPUTS_PLOTS / 'model_comparison_gini.png'}")

    # --- plot: segment lift, thin-file vs full-bureau, by model ---
    pivot = segment_df.pivot(index="model", columns="segment", values="gini")
    pivot = pivot.reindex(MODEL_SCORE_FILES.keys())
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(pivot))
    width = 0.35
    ax.bar(x - width / 2, pivot["full_bureau"], width, label="Full-bureau segment", color="#4C72B0")
    ax.bar(x + width / 2, pivot["thin_file"], width, label="Thin-file segment", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Gini (test split)")
    ax.set_title("Segment-Level Discrimination: Thin-File vs Full-Bureau")
    ax.legend()
    plt.tight_layout()
    fig.savefig(config.OUTPUTS_PLOTS / "segment_lift_thin_file.png", dpi=150)
    print(f"Saved {config.OUTPUTS_PLOTS / 'segment_lift_thin_file.png'}")

    # --- plot: incremental Gini lift from adding alternative data, isolated by segment ---
    # (Model 2a fused vs Model 1c bureau-only-XGBoost ablation -- same model class, so this
    # isolates the alternative-data effect from the logistic-vs-tree model-class effect)
    lift_pivot = segment_df.pivot(index="model", columns="segment", values="gini")
    fused = lift_pivot.loc["Model 2a: Fused (XGBoost, bureau+alt+core)"]
    bureau_xgb = lift_pivot.loc["Model 1c: Bureau-only (XGBoost, ablation)"]
    lift = (fused - bureau_xgb).reindex(["full_bureau", "thin_file"])

    fig, ax = plt.subplots(figsize=(6.5, 5))
    bars = ax.bar(["Full-bureau\nsegment", "Thin-file\nsegment"], lift.values,
                   color=["#4C72B0", "#DD8452"])
    for bar, v in zip(bars, lift.values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.001, f"+{v:.3f}", ha="center", fontsize=10)
    ax.set_ylabel("Incremental Gini (Model 2a fused minus Model 1c bureau-only-XGBoost)")
    ax.set_title("Alternative-Data Lift Is Larger Where Bureau Data Is Thin")
    plt.tight_layout()
    fig.savefig(config.OUTPUTS_PLOTS / "alt_data_lift_by_segment.png", dpi=150)
    print(f"Saved {config.OUTPUTS_PLOTS / 'alt_data_lift_by_segment.png'}")
    print(f"\nIncremental Gini from alternative data: full_bureau={lift['full_bureau']:.3f}, "
          f"thin_file={lift['thin_file']:.3f}")

    # --- ROC curves, test split ---
    fig, ax = plt.subplots(figsize=(7, 7))
    for model_name, scores in all_scores.items():
        test = scores[scores["split"] == "test"]
        fpr, tpr, _ = roc_curve(test[config.TARGET_COL], test["score"])
        auc = (gini_score(test[config.TARGET_COL], test["score"]) + 1) / 2
        ax.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Test Split")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    fig.savefig(config.OUTPUTS_PLOTS / "roc_curves.png", dpi=150)
    print(f"Saved {config.OUTPUTS_PLOTS / 'roc_curves.png'}")

    return overall_df, segment_df


if __name__ == "__main__":
    main()
