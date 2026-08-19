"""Stage 7: champion-challenger simulation. Champion = Model 1 (bureau-only WOE logistic, the
brief's "current baseline"). Challenger = Model 2a (fused XGBoost, best standalone Gini from
Stage 3). Both scored on the same held-out test split, so this is a fair like-for-like comparison.

Run: python -m src.champion_challenger
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

CHAMPION_FILE = "scores_model1_bureau_baseline.parquet"
CHALLENGER_FILE = "scores_model2a_fused.parquet"
REFERENCE_APPROVAL_RATE = 0.50  # matches Stage 5's auto-approve band for the challenger
ASSUMED_LOSS_GIVEN_DEFAULT = 0.45  # illustrative only -- typical unsecured-consumer LGD assumption


def load_paired_scores():
    champ = pd.read_parquet(config.DATA_PROCESSED / CHAMPION_FILE)
    chall = pd.read_parquet(config.DATA_PROCESSED / CHALLENGER_FILE)
    champ = champ[champ["split"] == "test"][[config.ID_COL, "score", config.TARGET_COL]].rename(
        columns={"score": "champion_score"}
    )
    chall = chall[chall["split"] == "test"][[config.ID_COL, "score"]].rename(
        columns={"score": "challenger_score"}
    )
    df = champ.merge(chall, on=config.ID_COL)
    assert len(df) == len(champ), "score files not aligned on the same test population"

    credit = pd.read_parquet(config.DATA_PROCESSED / "train_features.parquet",
                              columns=[config.ID_COL, "AMT_CREDIT"])
    df = df.merge(credit, on=config.ID_COL)
    return df


def approval_bad_rate_curve(df: pd.DataFrame, score_col: str, rates=np.arange(0.05, 1.0, 0.05)) -> pd.DataFrame:
    """For each approval rate X%, approve the safest X% by score; report resulting bad rate."""
    sorted_df = df.sort_values(score_col)
    n = len(sorted_df)
    rows = []
    for rate in rates:
        cutoff_n = int(n * rate)
        approved = sorted_df.iloc[:cutoff_n]
        rows.append({
            "approval_rate": rate, "n_approved": cutoff_n,
            "bad_rate": approved[config.TARGET_COL].mean(),
            "bad_count": approved[config.TARGET_COL].sum(),
        })
    return pd.DataFrame(rows)


def bad_rate_at_approval_rate(df: pd.DataFrame, score_col: str, rate: float) -> float:
    sorted_df = df.sort_values(score_col)
    cutoff_n = int(len(sorted_df) * rate)
    return sorted_df.iloc[:cutoff_n][config.TARGET_COL].mean()


def approval_rate_at_bad_rate(df: pd.DataFrame, score_col: str, target_bad_rate: float) -> float:
    """Find the highest approval rate that keeps bad rate <= target_bad_rate."""
    sorted_df = df.sort_values(score_col).reset_index(drop=True)
    cum_bad = sorted_df[config.TARGET_COL].cumsum()
    cum_n = np.arange(1, len(sorted_df) + 1)
    cum_bad_rate = cum_bad / cum_n
    ok = np.where(cum_bad_rate <= target_bad_rate)[0]
    if len(ok) == 0:
        return 0.0
    return (ok.max() + 1) / len(sorted_df)


def swap_set_analysis(df: pd.DataFrame, rate: float = REFERENCE_APPROVAL_RATE) -> pd.DataFrame:
    df = df.copy()
    champ_cutoff = df["champion_score"].quantile(rate)
    chall_cutoff = df["challenger_score"].quantile(rate)
    df["champ_approve"] = df["champion_score"] <= champ_cutoff
    df["chall_approve"] = df["challenger_score"] <= chall_cutoff

    def _label(row):
        if row["champ_approve"] and row["chall_approve"]:
            return "stay_approved"
        if not row["champ_approve"] and not row["chall_approve"]:
            return "stay_declined"
        if row["champ_approve"] and not row["chall_approve"]:
            return "swapped_out (challenger declines)"
        return "swapped_in (challenger approves)"

    df["swap_group"] = df.apply(_label, axis=1)
    summary = df.groupby("swap_group").agg(
        n=(config.TARGET_COL, "count"), bad_count=(config.TARGET_COL, "sum"),
    ).reset_index()
    summary["bad_rate"] = summary["bad_count"] / summary["n"]
    summary["pct_of_population"] = summary["n"] / len(df)
    return summary, df


def main():
    df = load_paired_scores()
    print(f"Paired test population: {len(df):,} applicants, overall bad rate {df[config.TARGET_COL].mean():.4f}")

    champ_curve = approval_bad_rate_curve(df, "champion_score")
    chall_curve = approval_bad_rate_curve(df, "challenger_score")

    # --- headline business-impact comparisons ---
    champ_bad_at_ref = bad_rate_at_approval_rate(df, "champion_score", REFERENCE_APPROVAL_RATE)
    chall_bad_at_ref = bad_rate_at_approval_rate(df, "challenger_score", REFERENCE_APPROVAL_RATE)
    print(f"\n=== At matched {REFERENCE_APPROVAL_RATE:.0%} approval rate ===")
    print(f"Champion (Model 1) bad rate: {champ_bad_at_ref:.4f}")
    print(f"Challenger (Model 2a) bad rate: {chall_bad_at_ref:.4f}")
    print(f"Relative bad-rate reduction: {(1 - chall_bad_at_ref / champ_bad_at_ref):.1%}")

    chall_approval_at_champ_bad = approval_rate_at_bad_rate(df, "challenger_score", champ_bad_at_ref)
    print(f"\n=== At champion's matched bad rate ({champ_bad_at_ref:.4f}) ===")
    print(f"Champion approval rate: {REFERENCE_APPROVAL_RATE:.1%}")
    print(f"Challenger approval rate achieving the SAME bad rate: {chall_approval_at_champ_bad:.1%}")
    print(f"Additional approvals: {(chall_approval_at_champ_bad - REFERENCE_APPROVAL_RATE):.1%} of the book")

    # --- swap-set analysis ---
    swap_summary, swap_df = swap_set_analysis(df, REFERENCE_APPROVAL_RATE)
    print(f"\n=== Swap-set analysis at {REFERENCE_APPROVAL_RATE:.0%} approval rate ===")
    print(swap_summary.to_string(index=False))

    swap_path = config.OUTPUTS_TABLES / "champion_challenger_swap_sets.csv"
    swap_summary.to_csv(swap_path, index=False)
    print(f"\nSaved {swap_path}")

    # --- illustrative $ business impact ---
    n_total = len(df)
    n_approved_champ = int(n_total * REFERENCE_APPROVAL_RATE)
    bad_avoided = int(n_approved_champ * champ_bad_at_ref) - int(n_approved_champ * chall_bad_at_ref)
    avg_credit_approved = df.sort_values("champion_score").iloc[:n_approved_champ]["AMT_CREDIT"].mean()
    estimated_loss_avoided = bad_avoided * avg_credit_approved * ASSUMED_LOSS_GIVEN_DEFAULT
    print(f"\n=== Illustrative business impact (at matched {REFERENCE_APPROVAL_RATE:.0%} approval rate, "
          f"same book size) ===")
    print(f"Bad loans avoided: ~{bad_avoided} out of {n_approved_champ:,} approved")
    print(f"Average AMT_CREDIT in the approved book: {avg_credit_approved:,.0f}")
    print(f"Estimated exposure-at-default avoided (assuming LGD={ASSUMED_LOSS_GIVEN_DEFAULT:.0%}): "
          f"~{estimated_loss_avoided:,.0f} currency units "
          f"(illustrative only -- real portfolio $ impact needs actual loss-given-default and "
          f"exposure data, not a flat assumption)")

    # --- plots ---
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(champ_curve["approval_rate"], champ_curve["bad_rate"], marker="o",
            label="Champion: Model 1 (bureau-only)")
    ax.plot(chall_curve["approval_rate"], chall_curve["bad_rate"], marker="o",
            label="Challenger: Model 2a (fused)")
    ax.axvline(REFERENCE_APPROVAL_RATE, color="grey", linestyle="--", linewidth=1)
    ax.scatter([REFERENCE_APPROVAL_RATE], [champ_bad_at_ref], color="C0", zorder=5, s=80)
    ax.scatter([REFERENCE_APPROVAL_RATE], [chall_bad_at_ref], color="C1", zorder=5, s=80)
    ax.set_xlabel("Approval rate (safest X% approved)")
    ax.set_ylabel("Resulting bad rate")
    ax.set_title("Champion vs. Challenger: Approval Rate / Bad Rate Trade-off")
    ax.legend()
    plt.tight_layout()
    fig.savefig(config.OUTPUTS_PLOTS / "champion_challenger_tradeoff.png", dpi=150)
    print(f"\nSaved {config.OUTPUTS_PLOTS / 'champion_challenger_tradeoff.png'}")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    order = ["stay_declined", "swapped_out (challenger declines)", "swapped_in (challenger approves)", "stay_approved"]
    plot_df = swap_summary.set_index("swap_group").reindex(order).reset_index()
    colors = ["#8172B2", "#C44E52", "#55A868", "#4C72B0"]
    bars = ax.bar(plot_df["swap_group"], plot_df["bad_rate"], color=colors)
    for bar, n, pct in zip(bars, plot_df["n"], plot_df["pct_of_population"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                 f"n={n}\n({pct:.1%})", ha="center", fontsize=8)
    ax.set_ylabel("Bad rate within group")
    ax.set_title(f"Swap-Set Analysis at {REFERENCE_APPROVAL_RATE:.0%} Approval Rate")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    fig.savefig(config.OUTPUTS_PLOTS / "champion_challenger_swap_sets.png", dpi=150)
    print(f"Saved {config.OUTPUTS_PLOTS / 'champion_challenger_swap_sets.png'}")

    return champ_curve, chall_curve, swap_summary


if __name__ == "__main__":
    main()
