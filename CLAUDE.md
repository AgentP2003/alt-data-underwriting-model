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

## Locked-in decisions (Stage 1 — target & business framing)

- **Target**: use `TARGET` directly, no proxy. 1 = payment difficulty on early installments of
  *this* loan, 0 = no difficulty. Base rate 8.07% bad (24,825 / 307,511).
- **⚠️ CRITICAL FRAMING — this population is already-disbursed loans, not raw applicants.**
  `application_train` is Home Credit's *originated/funded* population — every row is a loan that
  was actually approved and disbursed in reality. There is no reject-inference data (declined
  applicants aren't in this dataset at all). **This must be reflected consistently everywhere the
  business problem is described** (README, docs/technical_summary.md, docs/business_summary.md,
  the Stage 8 risk-committee memo, and any Streamlit copy):
  - **Do NOT frame this as** "should we lend to this applicant at all" / a raw pre-approval
    screen on the general public.
  - **DO frame this as**: "given Home Credit's historical approval policy, re-score risk within
    the population of applicants who were approved and funded" — i.e. a portfolio risk model /
    underwriting model *rebuild* on booked accounts, used to refine an *existing* approval policy
    (tighten/loosen cutoffs, add a referral tier, decide who needs manual review) rather than to
    invent a from-scratch reject/accept decision. This is realistic — most underwriting model
    rebuilds in industry work exactly this way, since true reject data is rarely available (reject
    inference is its own hard problem, out of scope here).
  - The three-way decision framing (auto-approve / manual review / decline) should be understood
    as re-underwriting logic applied at renewal/repeat-application or portfolio-review time, not
    a first-time greenlight/redline decision on unknown applicants.
  - State this limitation explicitly in the technical write-up's limitations section, and in
    plain language in the business write-up (e.g. "this model refines who we approve and on what
    terms, using loans we've already booked — it doesn't yet tell us how it would treat people we
    currently reject, which would need a separate reject-inference study").
- **Policy population**: keep both Cash loans (90.5%, 8.3% bad) and Revolving loans (9.5%, 5.5%
  bad) — include `NAME_CONTRACT_TYPE` as a feature/segment rather than restricting to one product.
- **`CODE_GENDER == 'XNA'`**: 4 rows, data artifact — drop.
- **`DAYS_EMPLOYED == 365243`** (~18% of rows, mostly pensioners): placeholder for "not currently
  employed," not a real tenure value. Not a population exclusion (pensioners are a legitimate
  segment) — instead treat as missingness-as-signal: add flag `DAYS_EMPLOYED_ANOM` (1/0) and set
  the underlying value to NaN before any ratio/interaction features are built from it.
- **`application_test.csv`**: no `TARGET` — reserved for the Streamlit demo only (scoring
  unlabeled applicants), never used for metrics. All train/validation/OOT splits come from
  `application_train` only.
- **No true time-based OOT split available**: dataset has no calendar date, only relative
  `DAYS_*` offsets. For Stage 6 drift work, `SK_ID_CURR` order will be used as a rough
  chronological proxy — flagged explicitly as an imperfect workaround in the technical write-up,
  not presented as a real time-based validation.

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
