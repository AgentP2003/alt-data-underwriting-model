# Project Brief: Alternative-Data Underwriting Model (for Claude Code)

## Context (for Claude Code to read first)
I work as a Data Scientist at an NBFC and have already built a traditional credit underwriting
model using bureau/credit-line data. For my job-search portfolio, I want a **second, distinct
underwriting model** built on a **publicly available dataset that is NOT purely credit-bureau
or banking data** — I want to demonstrate that I can build risk models using **alternative
data** (behavioral, demographic, geographic, transactional-proxy, telecom, utility, psychometric,
etc.), since that's an increasingly real trend in NBFC/fintech underwriting (thin-file /
new-to-credit customers).

This should NOT be a generic "train a classifier, report AUC" project. I want it to read like a
real underwriting workflow a risk team would actually run — including business framing,
monitoring, and decisioning — so I can talk about it confidently in interviews.

**Before starting, ask me clarifying questions on anything ambiguous below, and propose your
recommendation with reasoning at each major stage before proceeding** (dataset choice, target
definition, feature engineering approach, model choice, cutoffs/policy). Don't just execute
silently — treat this like a stakeholder conversation.

---

## Stage 0 — Dataset & Fusion Strategy (Locked In)
**Confirmed dataset: Home Credit Default Risk (Kaggle).**

**Important: I do NOT want an alternative-data-only model.** The point is to demonstrate that I
can combine traditional bureau/credit data WITH alternative data — either as one unified feature
set, or as an ensemble of a "bureau model" + an "alternative-data model." This mirrors how NBFCs
actually augment bureau-based underwriting with alternative signals for thin-file or borderline
applicants, rather than replacing bureau data entirely.

- This dataset separates cleanly into a bureau table (`bureau.csv`, `bureau_balance.csv`) and
  several alternative/behavioral tables (`previous_application.csv`,
  `installments_payments.csv`, `credit_card_balance.csv`, `POS_CASH_balance.csv`, plus core
  demographic/application fields in `application_train.csv` / `application_test.csv`)
- This lets me build a clean **bureau-only baseline model** and a **bureau + alternative-data
  fused model** (or an ensemble of the two) on the SAME population — a strong, defensible
  before/after comparison for interviews ("bureau-only model got X Gini, adding behavioral/
  transactional data improved it to Y Gini, especially for thin-file segments")
- Has a real target (`TARGET`), so delinquency mapping is clean, not a proxy
- Home Credit operates in India and other emerging markets, so the business model is directly
  relevant to NBFC-style lending even though the raw data isn't India-tagged

Before starting, confirm the exact download source/method for the dataset (Kaggle API vs.
manual download — flag if Kaggle credentials/API key setup is needed), and confirm table sizes
and join keys (`SK_ID_CURR` / `SK_ID_PREV`) before proceeding to Stage 1.

**Tooling constraint: Python only, no SQL.** Use pandas/duckdb-as-a-library-if-needed-but-not-
SQL-syntax, or plain pandas joins/groupby for all aggregation, joins, and cohort/decile tables.
Do not use SQL (no raw SQL strings, no sqlite/duckdb SQL queries) anywhere in this project —
including for the aggregation and decile/cohort analysis steps originally suggested. Everything
should be pandas/numpy end to end.

---

## Stage 1 — Target & Business Framing
- Define the "bad" outcome clearly (e.g., 90+ DPD, default flag, or a defensible proxy if the
  raw dataset doesn't have one — explain the proxy logic if used)
- Frame the business problem the way a risk team would: "Should we lend to this
  applicant, and at what terms?" — not just "predict 0/1"
- Propose a policy population (e.g., exclude existing defaulters, fraud flags, etc.) and explain why

## Stage 2 — Feature Engineering (this is where creativity should show)
- Engineer features across categories, not just raw columns — e.g.:
  - Behavioral/utilization-style ratios
  - Demographic + geographic risk signals (state/region-level aggregation, urban/rural proxies)
  - Interaction features (e.g., income-to-obligation ratios, stability proxies like
    employment tenure × income)
  - If the dataset has any time/app/device signals, engineer recency/frequency-style features
- Do basic WOE/IV (Weight of Evidence / Information Value) analysis on key features to show
  standard credit-risk feature selection practice, not just generic feature importance
- Flag and treat missing data the way an underwriting team would (not just mean-impute
  everything — explain when missingness itself is signal)

## Stage 3 — Modeling (Bureau + Alternative-Data Fusion)
This is the core of the project — show the bureau-vs-alternative-data comparison explicitly:
- **Model 1 (Bureau-only baseline)**: logistic regression with WOE-binned bureau + core
  application features — the "traditional" underwriting model, interpretable and
  regulator-friendly
- **Model 2 (Bureau + Alternative fused)**: build this two ways and compare which works better —
  (a) **feature-level fusion**: one XGBoost/LightGBM model trained on bureau + alternative
  features together, and (b) **ensemble/stacking**: a separate "alternative-data model" whose
  output score is blended/stacked with Model 1's score (e.g., via logistic blending or a
  meta-learner)
- Compare all approaches not just on AUC but on **Gini, KS statistic, and PSI (population
  stability)** — the actual metrics risk teams report
- Specifically highlight performance **by segment** — e.g., thin-file / low-bureau-score
  applicants — since that's precisely where alternative data is supposed to add the most value.
  Show whether the fused/ensemble model improves discrimination specifically for that segment,
  not just in aggregate
- Explain the trade-off: why a bank might still deploy the simpler bureau-only model for
  regulatory/explainability reasons even if the fused model performs better, and how a
  two-stage policy (bureau model first, alternative-data model as override/referral logic for
  borderline scores) could be a realistic production compromise

## Stage 4 — Explainability (SHAP)
- Global SHAP summary (feature importance + directionality)
- Local SHAP explanation for individual applicants — this should feed directly into the
  Streamlit demo (a field officer sees WHY a customer got their score, not just the number)
- Compare SHAP-based reasoning against WOE/IV findings from Stage 2 — do they agree? If not,
  discuss why

## Stage 5 — Deciling & Bad Rate Analysis
- Score-based decile/rank-ordering table (bad rate by decile, cumulative bad capture)
- Show rank-ordering is monotonic (or explain/fix if it isn't) — this is a standard model
  validation check in credit risk
- Translate deciles into a **policy recommendation**: e.g., "auto-approve top 3 deciles,
  manual review next 3, auto-reject bottom 2" with the bad rate and volume trade-off at each cut

## Stage 6 — Drift Monitoring
- Simulate or split data to show **Population Stability Index (PSI)** across time periods
  (train vs OOT, or split by a time-like variable if the dataset has one)
- Show feature-level drift, not just score drift
- Explain what a risk team would do operationally when drift crosses a threshold (retrain
  trigger, manual override, etc.)

## Stage 7 — A/B Testing / Champion-Challenger
- Design a champion-challenger framework: current baseline model vs new alternative-data model
- Simulate an A/B test (e.g., random population split, or swap-set analysis comparing who each
  model would approve/reject differently)
- Report on approval rate change, bad rate change, and estimated business impact
  (e.g., "X% more approvals at similar bad rate" or "same approvals at Y% lower bad rate")

## Stage 8 — Business Recommendation
- Write a short "risk committee memo" style summary: model performance, recommended cutoff,
  expected portfolio impact, key risks/limitations of using this alternative dataset in
  production, and a monitoring plan
- This should read like something I'd actually present to a credit policy team

## Stage 9 — Streamlit Deployment (Field Officer Demo)
- Build a Streamlit app simulating a **field officer login and score-a-customer flow**:
  - Simple login/role screen (field officer view)
  - Form to input a new applicant's details (mapped to the model's features)
  - On submit: show predicted risk score/probability, decile/risk band, and a **SHAP waterfall
    or force plot** explaining the decision in plain language a non-technical field officer
    could understand (e.g., "Approved — driven by stable income history and low obligation
    ratio" rather than raw SHAP values)
  - Optional: a small dashboard tab showing portfolio-level bad rate by decile and drift status,
    as if the officer's manager were also using the tool
- Keep the UI clean and realistic — this is meant to demo well in an interview, so it should
  look like a plausible internal tool, not a generic ML demo

---

## Working Style Instructions for Claude Code
- Work stage by stage. After each stage, summarize what was done, show key outputs/plots, and
  ask if I want to adjust before moving to the next stage
- Use Python only end to end (pandas/numpy/sklearn/xgboost/shap as needed) — no SQL anywhere,
  including for joins, aggregations, or cohort/decile tables. Use pandas merge/groupby for all
  of that.
- Save intermediate outputs (cleaned data, model artifacts, plots) to clear folders
  (`data/`, `models/`, `outputs/`, `app/` for the Streamlit app)
- Keep a running `CLAUDE.md` or `README.md` documenting decisions made and why — I'll use this
  to explain my thought process in interviews
- **Keep a running log file** (`logs/project_log.md` or similar) updated throughout the project
  — every session, append a dated entry noting: what was done, key decisions made and why,
  any issues/blockers hit and how they were resolved, and what's next. This is separate from
  the README (which should stay a clean summary) — the log is the messy, chronological
  record so I can pick up context quickly across multi-day sessions and also reference it if
  I'm asked "walk me through your process" in an interview

## Final Deliverables (produce at the very end, after all stages are complete)
In addition to the code, models, and Streamlit app, produce **two separate write-ups**:

1. **Technical document** (for a data science/risk audience — e.g., hiring panel, technical
   interviewer) — should cover: dataset and fusion approach, feature engineering (including
   WOE/IV), modeling approach and comparison (bureau-only vs. fused/ensemble), key metrics
   (Gini, KS, PSI), SHAP-based explainability findings, deciling and rank-ordering results,
   drift analysis, A/B/champion-challenger results, and technical limitations/caveats of using
   this dataset. Assume the reader knows credit risk and ML terminology — be precise and
   quantitative, include the actual numbers/plots, don't oversimplify.

2. **Non-technical document** (for a business/general audience — e.g., a recruiter, a risk
   committee, or someone unfamiliar with ML) — should cover the same project but explained in
   plain business language: what problem this solves, why alternative data matters for
   underwriting (especially thin-file customers), what the model found in intuitive terms (no
   raw SHAP values or Gini — translate to "customers with X pattern tend to repay better"),
   what business decision/policy this supports, and the expected impact (e.g., "X% more
   approvals at similar risk" or "same approvals at lower bad rate"). Should read like a
   memo a non-technical stakeholder could understand in one pass, with simple visuals only.

Save both as clearly named files (e.g., `docs/technical_summary.md` and
`docs/business_summary.md`) so I can reference or convert either one into a PDF/deck later.
