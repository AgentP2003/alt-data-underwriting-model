"""Stage 2: compute WOE/IV for every engineered feature, save summary table + top-IV plot.

Run: python -m src.run_woe_iv
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from . import config
from .woe_iv import calculate_woe_iv, compute_iv_for_features

EXCLUDE_COLS = {config.ID_COL, config.TARGET_COL}


def main():
    df = pd.read_parquet(config.DATA_PROCESSED / "train_features.parquet")
    manifest = pd.read_csv(config.OUTPUTS_TABLES / "feature_manifest.csv").set_index("feature")

    features = [c for c in df.columns if c not in EXCLUDE_COLS]
    print(f"Computing IV for {len(features)} features on {len(df):,} rows...")

    iv_table = compute_iv_for_features(df, features, target_col=config.TARGET_COL, bins=10)
    iv_table["bucket"] = iv_table["feature"].map(manifest["bucket"]).fillna("core")
    iv_table["source_table"] = iv_table["feature"].map(manifest["source_table"]).fillna("application (engineered)")

    out_path = config.OUTPUTS_TABLES / "woe_iv_summary.csv"
    iv_table.to_csv(out_path, index=False)
    print(f"Saved {out_path}")
    print("\nTop 25 features by IV:")
    print(iv_table.head(25).to_string(index=False))
    print("\nIV strength distribution:")
    print(iv_table["strength"].value_counts())
    print("\nIV strength by bucket (median IV):")
    print(iv_table.groupby("bucket")["iv"].agg(["median", "mean", "count"]))

    # --- top-30 IV bar chart, colored by bucket ---
    top30 = iv_table.dropna(subset=["iv"]).head(30).iloc[::-1]
    palette = {"core": "#4C72B0", "bureau": "#DD8452", "alternative": "#55A868"}
    colors = top30["bucket"].map(palette).fillna("#888888")

    fig, ax = plt.subplots(figsize=(9, 10))
    ax.barh(top30["feature"], top30["iv"], color=colors)
    ax.set_xlabel("Information Value (IV)")
    ax.set_title("Top 30 Features by Information Value")
    ax.axvline(0.1, color="grey", linestyle="--", linewidth=1, label="medium threshold (0.1)")
    ax.axvline(0.3, color="black", linestyle="--", linewidth=1, label="strong threshold (0.3)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in palette.values()]
    ax.legend(handles + [plt.Line2D([0], [0], color="grey", linestyle="--"),
                          plt.Line2D([0], [0], color="black", linestyle="--")],
              list(palette.keys()) + ["medium (0.1)", "strong (0.3)"], loc="lower right", fontsize=8)
    plt.tight_layout()
    plot_path = config.OUTPUTS_PLOTS / "top30_iv_features.png"
    fig.savefig(plot_path, dpi=150)
    print(f"\nSaved {plot_path}")

    # --- WOE trend plot for the single highest-IV feature per bucket (sanity check monotonicity) ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, bucket in zip(axes, ["core", "bureau", "alternative"]):
        sub = iv_table[iv_table["bucket"] == bucket].dropna(subset=["iv"])
        if sub.empty:
            continue
        top_feat = sub.iloc[0]["feature"]
        woe_tbl, iv_val = calculate_woe_iv(df, top_feat, target_col=config.TARGET_COL, bins=10)
        x = range(len(woe_tbl))
        ax.bar(x, woe_tbl["woe"], color=palette[bucket])
        ax.set_xticks(list(x))
        ax.set_xticklabels(woe_tbl[top_feat].astype(str), rotation=75, ha="right", fontsize=7)
        ax.set_title(f"{bucket}: {top_feat}\nIV={iv_val:.3f}", fontsize=10)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel("WOE")
    plt.tight_layout()
    woe_plot_path = config.OUTPUTS_PLOTS / "top_feature_woe_by_bucket.png"
    fig.savefig(woe_plot_path, dpi=150)
    print(f"Saved {woe_plot_path}")


if __name__ == "__main__":
    main()
