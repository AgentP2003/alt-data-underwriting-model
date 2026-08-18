"""Stage 5: score-based deciling, rank-ordering check, and an approve/review/decline policy cut
for Model 2a (the fused model — the champion candidate carried into Stage 7).

Convention: decile 1 = SAFEST 10% (lowest predicted bad-probability), decile 10 = RISKIEST 10%.
This matches how the business would talk about it ("approve the top deciles"), even though the
raw model output is a bad-probability where higher = riskier.

Run: python -m src.decile_analysis
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

MODEL_SCORE_FILE = "scores_model2a_fused.parquet"
N_DECILES = 10


def build_decile_table(scores: pd.DataFrame) -> pd.DataFrame:
    df = scores.copy().sort_values("score").reset_index(drop=True)
    # decile 1 = safest (lowest score) ... decile 10 = riskiest (highest score)
    df["decile"] = pd.qcut(df["score"].rank(method="first"), N_DECILES, labels=False) + 1

    tbl = df.groupby("decile").agg(
        n=("score", "count"),
        score_min=("score", "min"),
        score_max=("score", "max"),
        score_mean=("score", "mean"),
        bad_count=(config.TARGET_COL, "sum"),
    ).reset_index()
    tbl["bad_rate"] = tbl["bad_count"] / tbl["n"]
    tbl["good_count"] = tbl["n"] - tbl["bad_count"]

    total_bad = tbl["bad_count"].sum()
    total_n = tbl["n"].sum()

    # cumulative FROM THE RISKIEST DECILE DOWN -- answers "if we decline/review deciles from
    # 10 down through this one, what % of bads have we kept out, and what % of the book is that?"
    tbl_desc = tbl.sort_values("decile", ascending=False).copy()
    tbl_desc["cum_bad_count_from_riskiest"] = tbl_desc["bad_count"].cumsum()
    tbl_desc["cum_bad_capture_pct"] = tbl_desc["cum_bad_count_from_riskiest"] / total_bad
    tbl_desc["cum_population_pct"] = tbl_desc["n"].cumsum() / total_n
    tbl = tbl_desc.sort_values("decile").reset_index(drop=True)

    overall_bad_rate = total_bad / total_n
    tbl["bad_rate_index_vs_overall"] = tbl["bad_rate"] / overall_bad_rate
    return tbl


def check_monotonic(tbl: pd.DataFrame) -> tuple[bool, list]:
    bad_rates = tbl.sort_values("decile")["bad_rate"].tolist()
    violations = [
        (i + 1, i + 2) for i in range(len(bad_rates) - 1) if bad_rates[i + 1] < bad_rates[i]
    ]
    return len(violations) == 0, violations


def recommend_policy(tbl: pd.DataFrame) -> pd.DataFrame:
    """Data-driven approve/review/decline cut based on the bad-rate index vs. portfolio average.

    Approve: deciles running at <=0.5x the overall bad rate.
    Decline: deciles running at >=2.5x the overall bad rate.
    Review: everything in between.
    """
    def _band(idx):
        if idx <= 0.5:
            return "auto-approve"
        if idx >= 2.5:
            return "auto-decline"
        return "manual-review"

    tbl = tbl.copy()
    tbl["policy_band"] = tbl["bad_rate_index_vs_overall"].apply(_band)
    return tbl


def main():
    scores = pd.read_parquet(config.DATA_PROCESSED / MODEL_SCORE_FILE)
    test_scores = scores[scores["split"] == "test"]

    tbl = build_decile_table(test_scores)
    is_monotonic, violations = check_monotonic(tbl)
    tbl = recommend_policy(tbl)

    print(tbl.to_string(index=False))
    print(f"\nMonotonic rank-ordering: {is_monotonic}")
    if violations:
        print(f"Violations at decile pairs: {violations}")

    out_path = config.OUTPUTS_TABLES / "decile_table.csv"
    tbl.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")

    policy_summary = tbl.groupby("policy_band").agg(
        n=("n", "sum"), bad_count=("bad_count", "sum"),
    ).reset_index()
    policy_summary["bad_rate"] = policy_summary["bad_count"] / policy_summary["n"]
    policy_summary["pct_of_population"] = policy_summary["n"] / policy_summary["n"].sum()
    band_order = {"auto-approve": 0, "manual-review": 1, "auto-decline": 2}
    policy_summary["_order"] = policy_summary["policy_band"].map(band_order)
    policy_summary = policy_summary.sort_values("_order").drop(columns="_order")
    print("\n=== Policy band summary ===")
    print(policy_summary.to_string(index=False))
    policy_summary.to_csv(config.OUTPUTS_TABLES / "policy_band_summary.csv", index=False)

    # --- plot: bad rate by decile, with policy bands shaded ---
    fig, ax1 = plt.subplots(figsize=(10, 6))
    band_colors = {"auto-approve": "#55A868", "manual-review": "#DD8452", "auto-decline": "#C44E52"}
    bar_colors = tbl["policy_band"].map(band_colors)
    ax1.bar(tbl["decile"], tbl["bad_rate"], color=bar_colors)
    overall_bad_rate = test_scores[config.TARGET_COL].mean()
    ax1.axhline(overall_bad_rate, color="black", linestyle="--", linewidth=1,
                label=f"portfolio avg bad rate ({overall_bad_rate:.1%})")
    ax1.set_xlabel("Decile (1 = safest 10%, 10 = riskiest 10%)")
    ax1.set_ylabel("Observed bad rate")
    ax1.set_xticks(tbl["decile"])
    ax1.set_title("Bad Rate by Score Decile (Model 2a, test split) — Policy Bands")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in band_colors.values()]
    ax1.legend(handles + [plt.Line2D([0], [0], color="black", linestyle="--")],
               list(band_colors.keys()) + [f"portfolio avg ({overall_bad_rate:.1%})"])
    for _, row in tbl.iterrows():
        ax1.text(row["decile"], row["bad_rate"] + 0.002, f"{row['bad_rate']:.1%}", ha="center", fontsize=8)
    plt.tight_layout()
    fig.savefig(config.OUTPUTS_PLOTS / "decile_bad_rate.png", dpi=150)
    print(f"\nSaved {config.OUTPUTS_PLOTS / 'decile_bad_rate.png'}")

    # --- plot: cumulative bad capture (gains chart) ---
    fig, ax = plt.subplots(figsize=(8, 6))
    gains = tbl.sort_values("decile", ascending=False)
    x = [0] + gains["cum_population_pct"].tolist()
    y = [0] + gains["cum_bad_capture_pct"].tolist()
    ax.plot(x, y, marker="o", label="Model 2a (fused)")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="random")
    ax.set_xlabel("Cumulative % of population (ranked riskiest -> safest)")
    ax.set_ylabel("Cumulative % of bad loans captured")
    ax.set_title("Cumulative Gains Chart")
    ax.legend()
    plt.tight_layout()
    fig.savefig(config.OUTPUTS_PLOTS / "cumulative_gains.png", dpi=150)
    print(f"Saved {config.OUTPUTS_PLOTS / 'cumulative_gains.png'}")

    return tbl, policy_summary


if __name__ == "__main__":
    main()
