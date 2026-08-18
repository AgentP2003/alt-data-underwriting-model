# CLAUDE.md — Project Context for Claude Code

This file documents the decisions behind this project and why, so future sessions (and the user,
when prepping for interviews) can pick up context quickly. Update it whenever a non-obvious
decision is made. For the messy chronological blow-by-blow, see `logs/project_log.md`. For the
clean project overview, see `README.md`.

## What this project is

A second, distinct underwriting model (portfolio piece #2, alongside an existing traditional
bureau-based model built at the user's NBFC job) that demonstrates **bureau + alternative-data
fusion** for credit risk — the pattern real NBFC/fintech risk teams use for thin-file / new-to-
credit applicants. Not a "train a classifier, report AUC" exercise — it's built to read like an
underwriting workflow: business framing, WOE/IV, segment-level lift analysis, SHAP explainability,
deciling/policy cutoffs, drift monitoring, champion-challenger, and a Streamlit field-officer demo.

## Locked-in decisions (Stage 0)

- **Dataset**: Home Credit Default Risk (Kaggle competition). Chosen because it cleanly separates
  into a bureau table (`bureau.csv`, `bureau_balance.csv`) and alternative/behavioral tables
  (`previous_application.csv`, `installments_payments.csv`, `credit_card_balance.csv`,
  `POS_CASH_balance.csv`, plus demographics in `application_train/test.csv`) on the **same
  population**, joined on `SK_ID_CURR` (and `SK_ID_PREV` for previous-application-linked tables).
  Has a real target (`TARGET`), not a proxy.
- **Not alternative-data-only**: the project fuses bureau + alternative data (feature-level fusion
  AND ensemble/stacking), not a replacement of bureau data.
- **Tooling constraint**: Python only, end to end. No SQL anywhere (no raw SQL strings, no
  sqlite/duckdb SQL syntax) — all joins/aggregation via pandas merge/groupby, even for
  cohort/decile tables.
- **Data acquisition**: user downloaded the competition zip manually from Kaggle (no Kaggle API
  key configured on this machine as of project start) and provided the local path for
  Claude Code to unzip/organize into `data/raw/`.
- **Version control**: plain git repo initialized locally (no remote yet as of project start).

## Working style (per user's brief)

- Work stage by stage (see `docs/underwriting_project_prompt.md` for the full original brief,
  copied in for reference — Stages 0-9). After each stage: summarize what was done, show key
  outputs/plots, and ask before moving on.
- Propose recommendation + reasoning at each major decision point (target definition, feature
  engineering approach, model choice, cutoffs/policy) rather than executing silently.
- Append a dated entry to `logs/project_log.md` every session.

## Repo layout

```
data/raw/          # unmodified Kaggle CSVs
data/interim/       # intermediate joined/cleaned tables
data/processed/      # final model-ready feature tables
models/              # trained model artifacts (bureau-only, fused, ensemble/meta-learner)
outputs/plots/       # SHAP plots, decile charts, PSI charts, etc.
outputs/tables/      # WOE/IV tables, decile tables, metric comparison tables
app/                 # Streamlit field-officer demo
docs/                # technical_summary.md, business_summary.md, original prompt
logs/project_log.md  # chronological session log
notebooks/           # exploratory analysis (if any)
src/                 # reusable Python modules (feature engineering, modeling, scoring)
```

## Open questions / things to confirm with user as we go

(Populated stage by stage — see project_log.md for resolution.)
