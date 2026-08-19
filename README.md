# Alternative-Data Underwriting Model

Portfolio project: a credit risk underwriting model built on the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk)
dataset, demonstrating how NBFC/fintech risk teams fuse traditional bureau data with
alternative/behavioral data to underwrite thin-file and new-to-credit applicants.

This is a companion piece to a traditional bureau-based underwriting model — where that project
shows the standard approach, this one shows how alternative data (transactional history, previous
application behavior, installment payment patterns, POS/credit card usage, demographics) can be
fused with bureau data to extend coverage and lift performance, especially for applicants with
thin or no bureau history.

**Framing note:** `application_train` is Home Credit's *already-disbursed* loan population, not a
raw applicant pool — there's no reject-inference data. So this model is framed as a **portfolio
risk model that refines an existing approval policy** (tightening/loosening cutoffs, adding a
manual-review tier for borderline scores) rather than a from-scratch accept/decline decision on
unknown applicants.

## Status

**Complete** — all 9 stages built, both final write-ups delivered. Headline result: fusing
alternative data with bureau data adds +0.040 Gini for full-bureau applicants vs. **+0.065 Gini
for thin-file applicants** — ~63% more lift exactly where bureau data is weakest.

## Structure

| Path | Contents |
|---|---|
| `data/raw/` | Unmodified Kaggle CSVs (not tracked here — competition data, not redistributed) |
| `data/interim/`, `data/processed/` | Intermediate and model-ready feature tables |
| `models/` | Trained model artifacts (Model 2a, the deployed champion candidate) |
| `outputs/plots/`, `outputs/tables/` | Charts and tables (WOE/IV, deciles, PSI, SHAP) |
| `app/` | Streamlit field-officer demo |
| `src/` | Reusable Python modules — the full reproducible pipeline |

## Approach at a glance

1. **Model 1 — Bureau-only baseline**: logistic regression on WOE-binned bureau + core
   application features (interpretable, regulator-friendly).
2. **Model 2 — Bureau + Alternative fused**: compared two ways — (a) feature-level fusion
   (single XGBoost/LightGBM on bureau + alternative features), (b) ensemble/stacking (separate
   alternative-data model blended with Model 1's score).
3. Evaluated on Gini, KS, PSI, and segment-level lift (thin-file vs. full-bureau applicants).
4. SHAP-based explainability, feeding a Streamlit demo simulating a field officer scoring a new
   applicant.
5. Deciling, drift monitoring, and a simulated champion-challenger A/B test.

The technical write-up, business write-up, and risk-committee memo produced at project completion
are kept as local documents rather than published in this repo.
