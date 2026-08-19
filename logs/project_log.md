# Project Log

Chronological, messy record of sessions — decisions, blockers, resolutions, next steps. See
`CLAUDE.md` for the clean decision summary and `README.md` for the project overview.

---

## 2026-08-18 — Project kickoff

**Done:**
- Read the project brief (`underwriting_project_prompt.md`, saved to `docs/` for reference).
- Confirmed Stage 0 is locked in: Home Credit Default Risk (Kaggle), bureau + alternative-data
  fusion, Python-only/no-SQL constraint.
- Asked user how they want to get the dataset (Kaggle API vs manual download vs guided setup).
  User chose **manual download** — no Kaggle API key configured on this machine yet.
- Scaffolded the repo: `data/{raw,interim,processed}`, `models/`, `outputs/{plots,tables}`,
  `app/`, `docs/`, `logs/`, `notebooks/`, `src/`, `.gitignore` (excludes raw/interim/processed
  data and model binaries from git — competition data shouldn't be redistributed and files are
  large), initialized a local git repo (no remote yet).
- Wrote initial `README.md` and `CLAUDE.md`.

**Decisions:**
- Data acquisition: manual download by user rather than Kaggle API, since no API credentials
  were set up. Revisit if this becomes a friction point (e.g. for reproducibility).
- Git repo is local-only for now; no remote configured — user hasn't indicated they want one yet.

**Blockers:**
- Waiting on user to download the Home Credit Default Risk competition zip from
  https://www.kaggle.com/c/home-credit-default-risk/data (requires joining the competition,
  which is free) and provide the local file path so it can be unzipped into `data/raw/`.

**Next:**
- Once data lands: verify table sizes and join keys (`SK_ID_CURR`, `SK_ID_PREV`), confirm they
  match expectations, then move into Stage 1 (target & business framing) with a proposed target
  definition and policy population for user sign-off before building anything.

**Data verification (same session, later):**
- User downloaded `home-credit-default-risk.zip` (~721MB compressed / ~2.68GB uncompressed, 10
  files) to the project root and pointed Claude Code at it. Unzipped into `data/raw/`.
- Row counts confirmed: `application_train` 307,511 rows (307,511 unique `SK_ID_CURR`, no dupes),
  `application_test` 48,744, `bureau` 1,716,428, `bureau_balance` 27,299,925,
  `previous_application` 1,670,214, `installments_payments` 13,605,401,
  `credit_card_balance` 3,840,312, `POS_CASH_balance` 10,001,358 (line counts minus header).
- Join keys confirmed present as expected: `SK_ID_CURR` links `application_*` ↔ `bureau` ↔
  `previous_application`/`installments_payments`/`credit_card_balance`/`POS_CASH_balance`;
  `SK_ID_BUREAU` links `bureau` ↔ `bureau_balance`; `SK_ID_PREV` links `previous_application` ↔
  the three behavior tables. This matches Stage 0's assumption exactly — no surprises.
- `TARGET` distribution: 8.07% bad (24,825 / 307,511), 91.93% good — real target, no proxy needed,
  as expected. Notably imbalanced (~11:1), will need to account for this in modeling
  (class weighting / threshold-independent metrics like Gini, KS rather than raw accuracy).
- Left `home-credit-default-risk.zip` in the project root (not deleted, not tracked by git since
  `*.zip` isn't explicitly ignored yet — should add it to `.gitignore` to avoid accidentally
  committing a 700MB file). User can delete the zip manually once confirmed the unzip worked.

**Next:** Stage 1 — propose bad-outcome definition (using `TARGET` directly, no proxy needed),
business framing, and policy population, for user sign-off.

**Stage 1 proposal + sign-off (same session):**
- Checked contract type mix (90.5% Cash / 9.5% Revolving, bad rates 8.3% / 5.5%), the
  `DAYS_EMPLOYED == 365243` anomaly (~18% of rows, mostly pensioners — known Home Credit
  placeholder for "not employed"), `CODE_GENDER == 'XNA'` (4 rows), and top missingness columns
  (mostly building/apartment-detail fields, 65-70% missing — likely genuinely not collected for
  many applicants, will treat as informative missingness in Stage 2, not drop the columns outright
  without checking IV first).
- Proposed: use `TARGET` as-is; three-way decision framing (auto-approve/review/decline); keep
  both contract types as a feature; drop the 4 XNA gender rows; flag+null out the
  `DAYS_EMPLOYED` anomaly rather than excluding those applicants; reserve `application_test` for
  the Streamlit demo only; flagged the lack of a real calendar-date field as a limitation for
  Stage 6.
- **User approved all of it**, with one correction: **explicitly treat `application_train` as an
  already-disbursed/originated population, not a raw applicant pool, and carry that framing
  consistently through every downstream artifact** (README, CLAUDE.md, technical summary,
  business summary, Stage 8 memo, Streamlit copy) — not just as a footnote in Stage 1. Updated
  `CLAUDE.md` with a `⚠️ CRITICAL FRAMING` block spelling out exactly how to phrase this
  everywhere (portfolio risk model refining an *existing* approval policy, not a from-scratch
  accept/decline decision — no reject-inference data available). Updated `README.md`'s framing
  note to match. **This is a standing constraint for the rest of the project — check `CLAUDE.md`
  before writing any user-facing description of what the model does.**

**Next:** Stage 2 — feature engineering across bureau + alternative tables, WOE/IV analysis,
deliberate missingness treatment (starting with `DAYS_EMPLOYED_ANOM` flag).

**Stage 2 — feature engineering + WOE/IV (same session):**
- Installed `lightgbm`, `shap`, `matplotlib`, `seaborn` (not present initially); pinned all key
  package versions to `requirements.txt`. Environment: pandas 3.0.5, numpy 2.4.6, xgboost 3.2.0.
- Built `src/` as a real package: `config.py`, `cleaning.py` (Stage 1 decisions — XNA gender drop,
  `DAYS_EMPLOYED_ANOM` flag+null), one feature module per source table
  (`features_bureau.py`, `features_previous_application.py`, `features_installments.py`,
  `features_credit_card.py`, `features_pos_cash.py`, `features_application.py`), `woe_iv.py`
  (WOE/IV calc, Siddiqi convention: WOE=ln(%good/%bad), TARGET==1 is bad), and two orchestrator
  scripts `build_features.py` / `run_woe_iv.py`.
- Feature scope: **22 bureau features** (utilization, overdue, active/closed mix, bureau_balance
  DPD-history aggregates), **40 alternative-data features** across `previous_application`
  (approval/refusal rate, credit-to-application ratio), `installments_payments` (late-payment
  ratio, underpayment ratio — direct repayment-punctuality signal), `credit_card_balance`
  (utilization, ATM drawing share, min-payment shortfall), `POS_CASH_balance` (DPD ratio,
  completion rate), and **137-141 core features** (raw application fields + engineered
  demographic/interaction ratios: age, employment tenure, income-to-credit/annuity ratios,
  region-mismatch count, document count, `EXT_SOURCE_MEAN/STD/MISSING_COUNT`).
- Added `THIN_FILE_FLAG` (no bureau record at all) and `HAS_PREV_APP_HISTORY` /
  `HAS_INSTALLMENT_HISTORY` / `HAS_CC_HISTORY` / `HAS_POS_HISTORY` coverage flags now, to be used
  for the Stage 3 segment-lift analysis — exact thin-file definition still to be confirmed with
  user at Stage 3 kickoff (built it into the feature table already since it's cheap, but treating
  it as a proposal, not locked in).
- Ran full pipeline over all 8 raw CSVs (largest: `installments_payments` 13.6M rows,
  `bureau_balance` 27.3M rows) — completed without memory issues (16GB machine). Output:
  `data/processed/train_features.parquet` (307,507 rows × 205 cols) and `test_features.parquet`
  (48,744 rows × 204 cols, no TARGET). Row-count assertion after each merge confirmed no
  fan-out from the left joins.
- **WOE/IV results** (`outputs/tables/woe_iv_summary.csv`, `outputs/plots/top30_iv_features.png`,
  `outputs/plots/top_feature_woe_by_bucket.png`): of 203 features, 104 not predictive (IV<0.02),
  91 weak (0.02-0.1), 5 medium (0.1-0.3), 2 strong (0.3-0.5), 1 flagged suspicious
  (`EXT_SOURCE_MEAN`, IV=0.608 — not leakage, just a composite of three already-strong known
  Home Credit predictors, will caveat in the technical write-up rather than drop it).
  Top individual features: `EXT_SOURCE_3` (0.329), `EXT_SOURCE_2` (0.306), `EXT_SOURCE_1`
  (0.151), `BUREAU_DEBT_TO_CREDIT_RATIO_MEAN` (0.139, bureau), `DAYS_EMPLOYED`/`EMPLOYED_YEARS`
  (0.111). Best alternative-data features land in the 0.05-0.07 "weak" band individually
  (`PREV_CREDIT_TO_APPLICATION_RATIO_MEAN` 0.070, `PREV_REFUSED_RATIO` 0.069, `CC_UTILIZATION_MEAN`
  0.064, `INSTAL_LATE_RATIO` 0.062) — expected at this stage; the real test of whether alternative
  data earns its place is combined/segment lift in Stage 3, not individual univariate IV.
- Sanity-checked WOE monotonicity for the top feature in each bucket (core/bureau/alternative) —
  all three show clean, monotonic WOE trends across bins, which is the standard scorecard
  validation check and a good sign the binning/aggregation logic is sound.
- **Bug fixed along the way**: initial IV run errored on `OCCUPATION_TYPE`/`ORGANIZATION_TYPE` —
  pandas 3.0 uses a native `str` dtype instead of `object` for strings, so the categorical-feature
  auto-detection (`dtype == object`) silently missed them and tried to quantile-bin text. Fixed by
  switching to `pd.api.types.is_numeric_dtype` instead of dtype-equality checks
  (`src/woe_iv.py`) — worth remembering for pandas 3.x generally, not just this project.

**Next:** Stage 3 — modeling (bureau-only baseline vs. fused/ensemble), starting with confirming
the exact thin-file segment definition before training.

**Stage 3 — modeling (same session):**
- **User confirmed the strict thin-file definition**: zero bureau records (`BUREAU_LOAN_COUNT`
  is null). 44,020 / 307,507 applicants (14.3%).
- Built `src/split.py`: one fixed 70/15/15 train/valid/test split, stratified by `TARGET`, saved
  to `data/processed/split_assignment.parquet` so every stage references the identical split.
  This is separate from the Stage 6 OOT split (no real calendar date in this dataset — see
  Stage 1 caveat).
- Built `src/metrics.py` (Gini, KS, PSI — Siddiqi WOE convention, TARGET==1 is bad) and
  `src/woe_encoder.py` (fit-on-train/transform-anywhere WOE encoder — bin edges and WOE values
  are learned on train only, then applied unchanged elsewhere, unlike the exploratory
  `woe_iv.py` pass from Stage 2).
- **Model 1 (bureau-only WOE logistic)**: `src/feature_selection.py` deduped near-identical
  feature families (raw days vs. years, the AVG/MODE/MEDI building-stat triplets, `EXT_SOURCE_MEAN`/
  `STD` vs. the three components) before ranking by IV, landing on 37 features (9 bureau, 28
  core/demographic) at IV≥0.03. Test Gini = **0.505**, KS = 0.383. Stable across train/valid/test
  (no overfitting) and PSI(train, test) = 0.0003 (expected — random stratified split, not a real
  time split).
- **Added an ablation not in the original brief**: `src/model1c_bureau_xgb.py` — same 37
  bureau+core features as Model 1, but XGBoost instead of WOE-logistic. This isolates the
  "switching model class" effect from the "adding alternative data" effect, which a straight
  Model 1 (logistic) vs Model 2a (XGBoost, fused) comparison would otherwise conflate. Test Gini
  = **0.541** — i.e. model-class switch alone buys +0.036 Gini over Model 1.
- **Model 2a (feature-level fusion)**: `src/model2a_fused.py`, single XGBoost on all 203
  bureau+alternative+core features (categorical dtype native support, early-stopped on valid AUC
  at iteration 1401/2000). Test Gini = **0.585**, KS = 0.449 — i.e. adding alternative data on
  top of Model 1c buys another +0.044 Gini (larger than the model-class effect itself).
- **Model 2b (ensemble/stacking)**: `src/model2b_ensemble.py` — a separate alt-data-only
  XGBoost model (40 features, no bureau/core at all) scores Gini=0.360 standalone — genuinely
  predictive on its own, with zero bureau or demographic input. Blended with Model 1's score via
  a logistic meta-learner (deliberately fit on the VALID split's base-learner scores, not train,
  so the blend isn't just learning to trust whichever base model memorized train hardest — a
  simplified two-way-split alternative to full k-fold OOF stacking, documented as a scope
  trade-off in the technical write-up). Test Gini = **0.538** — better than Model 1 alone but
  worse than Model 2a's feature-level fusion.
- **Verdict on fusion vs. ensemble** (as the brief asked to compare): **feature-level fusion
  (Model 2a) beat ensemble/stacking (Model 2b)** on this dataset (0.585 vs 0.538 Gini) — trees
  can learn bureau×alternative interactions a linear two-score blend can't. Will frame in the
  write-up as the expected real-world trade-off: fusion performs better but is one opaque model;
  ensemble keeps Model 1 as a fully separate, auditable component with alt-data as a bolt-on
  override signal, which is the more realistic production path when bureau-model explainability
  is a hard regulatory requirement.
- **Segment lift — the central finding**: computed Gini separately for thin-file vs full-bureau
  applicants (`outputs/tables/segment_lift.csv`). Alternative data's incremental lift (Model 2a
  minus Model 1c, i.e. isolating the data effect from the model-class effect) is **+0.040 Gini in
  the full-bureau segment vs +0.065 Gini in the thin-file segment** — alternative data adds
  ~63% more discriminatory lift exactly where bureau data is weakest. This is the headline result
  for the interview story and for Stage 8's memo. Chart: `outputs/plots/alt_data_lift_by_segment.png`.
  Also notable: the alt-only model's Gini is essentially flat across segments (0.358 full-bureau
  vs 0.371 thin-file) — alternative data's *own* discriminatory power doesn't depend on whether
  someone has a bureau file, which is exactly why it's useful as a complement.
- All comparison/segment tables in `outputs/tables/model_comparison.csv` and `segment_lift.csv`;
  plots in `outputs/plots/` (`model_comparison_gini.png`, `segment_lift_thin_file.png`,
  `alt_data_lift_by_segment.png`, `roc_curves.png`). Models saved to `models/`.

**Next:** Stage 4 — SHAP explainability (global + local), compared against the Stage 2 WOE/IV
findings.

**Stage 4 — SHAP explainability (same session):**
- Built `src/shap_explain.py` around Model 2a (the fused XGBoost model) — `shap.TreeExplainer`
  on the raw booster. Hit two dtype snags getting there, both fixed:
  1. shap's internal `xgboost.DMatrix(X, **dmatrix_props)` call doesn't pass
     `enable_categorical=True` by default, so it rejected the pandas `category` dtype columns the
     booster was trained on. Fixed by setting `explainer.model._xgb_dmatrix_props =
     {"enable_categorical": True}` right after building the explainer.
  2. Local (single-applicant) explanations initially built the one-row input via
     `series.to_frame().T`, which collapses all columns to `object` dtype and breaks XGBoost's
     categorical split lookup. Fixed by requiring `explain_applicant_plain_language()` to take a
     proper one-row **DataFrame slice** (e.g. `df.loc[[id]]`) instead of a `Series`, preserving
     per-column dtypes — this is also the right shape for the Stage 9 Streamlit app to reuse
     directly.
  3. `explain_applicant_plain_language()` in `src/shap_explain.py` is written to be imported
     as-is by the Stage 9 Streamlit app (returns top-N drivers with a plain-language phrase per
     feature, not just raw SHAP numbers) — built now so Stage 9 doesn't have to duplicate this.
- **Global SHAP** (`outputs/plots/shap_global_summary.png`, `..._importance_bar.png`,
  `outputs/tables/shap_feature_importance.csv`, 5,000-row sample of the test split):
  `EXT_SOURCE_MEAN` dominates (mean |SHAP| 0.43, ~4x the next feature) — high external score
  pushes predicted bad-probability down, matching its WOE direction. Alternative-data features
  place strongly in the model's actual usage: `POS_CNT_INSTALMENT_FUTURE_MEAN` (#4),
  `INSTAL_LATE_RATIO` (#7), `PREV_CREDIT_TO_APPLICATION_RATIO_MEAN` (#12), `INSTAL_COUNT` (#13) —
  4 of the top 13 features by SHAP are alternative-data, more prominent here than their
  standalone IV ranks suggested (see comparison below).
- **Local explanations** (`outputs/plots/shap_local_examples.png`): four representative
  applicants — thin-file low/high risk, full-bureau low/high risk. The thin-file high-risk
  example's #2 driver is `PREV_REFUSED_RATIO` (an alternative-data feature, prior loan refusal
  rate) — a concrete illustration of alternative data carrying real weight specifically for a
  customer with no bureau file to fall back on, which is the project's central thesis playing out
  in one individual case.
- **SHAP vs. WOE/IV comparison** (asked for explicitly by the brief): Spearman rank correlation
  across all 203 features = **0.61** — moderate agreement, not identity, for a specific and
  explainable reason: WOE/IV is univariate (each feature scored in isolation), while SHAP
  reflects how the *trained model actually uses* correlated/redundant features together. Concrete
  case: `EXT_SOURCE_1/2/3` rank #2-4 individually by IV, but rank much lower (#11, #18, #19) by
  SHAP, because `EXT_SOURCE_MEAN` (their composite) absorbs most of the model's attention — a
  correlation-substitution effect IV can't see since it never looks at two features jointly.
  Conversely, several alternative-data features (`POS_CNT_INSTALMENT_FUTURE_MEAN`, `INSTAL_COUNT`,
  `POS_MONTHS_COUNT`) rank much higher in SHAP than IV, meaning the tree model found genuine
  interaction/nonlinear value in them that univariate binning missed — this directly reinforces
  the Stage 3 finding that alternative data's value shows up in combination, not isolation.

**Next:** Stage 5 — deciling and bad-rate analysis (score-based decile table, rank-ordering
check, policy recommendation).

**Stage 5 — deciling & bad-rate analysis (same session):**
- Built `src/decile_analysis.py` on Model 2a's test-split scores (the fused model — carried
  forward as the champion candidate for deciling/drift/champion-challenger, since it had the best
  standalone Gini; Stage 7 will still weigh the fusion-vs-ensemble explainability trade-off
  explicitly before any final recommendation).
- Convention: decile 1 = safest 10% (lowest predicted bad-probability), decile 10 = riskiest —
  chosen to match how a risk team actually talks about it ("approve the top deciles"), even
  though the raw model output is a bad-probability where higher = riskier.
- **Rank-ordering is perfectly monotonic** (`outputs/plots/decile_bad_rate.png`) — bad rate rises
  cleanly from 0.9% (decile 1) to 30.6% (decile 10) against an 8.1% portfolio average, zero
  violations. `outputs/tables/decile_table.csv` has the full breakdown (bad rate, bad-rate index
  vs. portfolio average, cumulative bad capture from the riskiest end).
- **Policy recommendation** (data-driven cut, not the brief's illustrative "3/3/2" — deviated
  deliberately and explained why): bands set by bad-rate index vs. portfolio average
  (<=0.5x -> auto-approve, >=2.5x -> auto-decline, else manual-review), landing on:
  - **Auto-approve**: deciles 1-5 (50% of applicants), bad rate 2.3% (0.28x portfolio avg)
  - **Manual-review**: deciles 6-9 (40% of applicants), bad rate 9.7% (1.2x portfolio avg)
  - **Auto-decline**: decile 10 (10% of applicants), bad rate 30.6% (3.8x portfolio avg),
    capturing 37.9% of all bad loans in just that one decile
  - `outputs/tables/policy_band_summary.csv` has the rolled-up numbers.
- Cumulative gains chart (`outputs/plots/cumulative_gains.png`) sits well above the random
  baseline across the whole curve — 80% of all bad loans are captured within the riskiest 40% of
  the book.

**Next:** Stage 6 — drift monitoring (PSI, train vs. OOT proxy split using SK_ID_CURR ordering,
feature-level drift, not just score drift).

**Stage 6 — drift monitoring (same session):**
- Built `src/drift_monitoring.py` on Model 2a (the fused champion candidate), using the **full**
  307,507-row population (not just the model-eval test split) sorted by `SK_ID_CURR` — first 80%
  = "reference/build" cohort, last 20% = "OOT" cohort. Added `psi_categorical()` to
  `src/metrics.py` for categorical/discrete features (the existing `psi()` is quantile-bin only,
  numeric).
- **Real SK_ID_CURR-proxy OOT split showed essentially zero drift**: score PSI = 0.0001
  ("stable"), 0 of the top 30 SHAP-ranked features crossed even the moderate (0.10) threshold,
  bad rate barely moved (8.11% reference vs 7.94% OOT). This is an **honest null result, not a
  bug** — `SK_ID_CURR` isn't a genuine time variable (flagged as a limitation back in Stage 1),
  so this split behaves close to a random split. Reporting it as-is rather than dressing it up.
- **Because the real proxy showed nothing, added a simulated stress scenario** to actually
  demonstrate the PSI framework catching drift and to give a concrete basis for the "what would a
  risk team do operationally" discussion the brief asks for. `simulate_stress_scenario()` in
  `src/drift_monitoring.py` applies an illustrative downturn shock to the OOT cohort: incomes
  compressed ~12%, a 15% job-loss-shock subset with employment tenure collapsed, `EXT_SOURCE_*`
  scores shifted down 0.08 (credit-condition tightening), card utilization +25%, installment
  lateness +30%. Magnitudes are illustrative, not calibrated to a real macro event — stated
  explicitly in the technical write-up.
- **Stress scenario results**: score PSI jumped to **0.105 ("moderate shift — monitor")**, and
  feature-level PSI showed something the aggregate score PSI alone would have hidden: individual
  `EXT_SOURCE_*` features crossed into **"significant shift — investigate/retrain"** territory
  (`EXT_SOURCE_2` PSI=0.624, `EXT_SOURCE_MEAN` PSI=0.371, `EXT_SOURCE_3` PSI=0.255) while the
  blended score PSI only registered "moderate." **This is the concrete argument for why the brief
  asks for feature-level drift, not just score drift** — a model can average out localized,
  severe drift in its most important individual inputs into a deceptively mild aggregate score
  shift. Tables: `outputs/tables/feature_drift_psi.csv` (real proxy) and
  `feature_drift_psi_stressed.csv` (simulated). Plots: `outputs/plots/drift_psi_summary.png`,
  `drift_psi_stressed_scenario.png`.
- **Operational response** (for Stage 8's memo): score PSI 0.10-0.25 -> increase monitoring
  cadence and pull a manual sample for review, no automatic action; score PSI >=0.25 OR any
  single top-driver feature (`EXT_SOURCE_*`, `BUREAU_DEBT_TO_CREDIT_RATIO_MEAN`) >=0.25 ->
  trigger a formal model review / retrain evaluation regardless of the aggregate score PSI,
  precisely because of the masking effect observed above; bad-rate drift on its own (concept
  drift) should trigger review even if PSI is stable, since a model can stay well-calibrated to
  population shape while its risk relationship with the target shifts.

**Next:** Stage 7 — champion-challenger / A/B simulation (baseline vs. alternative-data model,
swap-set analysis, approval/bad-rate business impact).

**Stage 7 — champion-challenger / A/B simulation (same session):**
- Built `src/champion_challenger.py`. **Champion = Model 1** (bureau-only WOE logistic, "the
  current baseline"), **Challenger = Model 2a** (fused XGBoost). Both scored on the same held-out
  test population (46,127 applicants) for a fair like-for-like comparison — this is a simulated
  A/B (swap-set analysis on historical data), not a live randomized test, and framed that way in
  the write-up.
- **Approval-rate/bad-rate trade-off curve** (`outputs/plots/champion_challenger_tradeoff.png`):
  challenger's curve sits strictly below the champion's at every approval rate from 5% to 95% —
  full dominance, not just an improvement at one arbitrary cutoff.
- **At matched 50% approval rate** (same book size as Stage 5's auto-approve band): champion bad
  rate 2.94% -> challenger bad rate 2.31% — a **21.6% relative bad-rate reduction** at the same
  approval volume.
- **At matched bad rate** (holding champion's 2.94% bad rate fixed): challenger can approve
  **63.9%** of applicants vs. champion's 50% — **+13.9 percentage points more approvals at the
  same risk level**. This is the more business-friendly framing ("grow the book without adding
  risk") vs. the bad-rate-reduction framing above ("same book, less risk") — reported both since
  a risk committee memo would want either lens depending on the current growth vs. risk-appetite
  priority.
- **Swap-set analysis at the 50% cutoff** (`outputs/plots/champion_challenger_swap_sets.png`,
  `outputs/tables/champion_challenger_swap_sets.csv`): 4,211 applicants swapped each direction
  (9.1% of the book). Bad rate in "swapped_in" (challenger newly approves) = 3.09%, bad rate in
  "swapped_out" (challenger newly declines) = 6.58% — more than double. This is the textbook-good
  swap-set signature: the challenger isn't just randomly reshuffling decisions, it's correctly
  identifying which of the champion's borderline calls to flip in each direction.
- **Illustrative business impact**: ~147 fewer bad loans in the approved book at the matched-50%
  cutoff; at an assumed 45% LGD (stated explicitly as an illustrative assumption, not derived
  from data) and the approved book's actual mean `AMT_CREDIT` (681,609), that's roughly
  ~45.1M currency units of estimated exposure-at-default avoided. Flagged clearly in the
  write-up that real portfolio $ impact needs actual LGD/exposure data the dataset doesn't
  provide.

**Next:** Stage 8 — business recommendation memo (risk-committee-style write-up pulling together
performance, recommended cutoff, portfolio impact, limitations, and monitoring plan from all
prior stages).

**Stage 8 — business recommendation memo (same session):**
- Wrote `docs/risk_committee_memo.md` — pulls together every prior stage into a single
  risk-committee-facing document: recommendation (pilot Model 2a via champion-challenger, with a
  two-stage bureau-first/fused-for-thin-file policy rather than immediate full cutover),
  performance table, segment impact, Stage 5's proposed cutoffs, Stage 7's business impact
  numbers, limitations, and Stage 6's monitoring plan.
- **New analysis done specifically for this memo's limitations section**: checked how much of
  the "alternative data" story is genuinely external vs. Home Credit's own repeat-customer
  history. Of the 44,020 no-bureau-file applicants, **95% still have some prior Home Credit
  history** (previous applications, installments, card/POS usage) — only **0.7% of the total
  population (2,200 applicants) is a true blank slate** with neither a bureau file nor any
  internal history. This is an important, previously-unstated caveat: the demonstrated lift
  mainly benefits *repeat* thin-file customers, not brand-new-to-any-lender applicants, since
  this dataset's "alternative" tables are Home-Credit-internal behavioral history, not truly
  external sources (telecom/utility/psychometric) as the original brief's motivating framing
  described. Flagged as the single most important caveat in Section 6 of the memo, and will
  carry into the technical/business write-ups.
- Memo also explicitly recommends a **two-stage policy** (bureau model first for full-bureau
  applicants, fused model specifically for thin-file/no-bureau applicants) rather than a full
  model swap — directly addressing the brief's Stage 3 ask about a realistic production
  compromise between the fusion and ensemble approaches.

**Next:** Stage 9 — Streamlit field-officer demo (login/role screen, applicant scoring form,
SHAP-based plain-language explanation, optional portfolio dashboard tab).

**Stage 9 — Streamlit field-officer demo (same session):**
- Built `app/streamlit_app.py` on Model 2a (the fused champion candidate), with three pages:
  **Score New Applicant** (intake form -> decision badge + plain-language SHAP), **Look Up
  Existing Applicant** (search real test-split applicants by ID, incl. the four Stage 4 SHAP
  examples), and **Portfolio Dashboard** (Branch-Manager-only: decile bad-rate chart, model
  comparison, drift status) — plus a login/role screen gating the dashboard to the "Branch
  Manager" role only.
- **Design decision on the intake form**: Model 2a needs 203 features; a field officer can
  realistically type ~20. Built `src/inference.py` to start from a population-median/mode
  "template" row, overwrite only the officer-entered fields, null out bureau/alternative-data
  columns when the officer indicates the applicant has no such history (consistent with how
  missingness is treated everywhere else in this project), and recompute engineered ratios via
  the *same* `features_application.build_application_features()` used in training, so the demo
  path can't silently drift out of sync with the real feature pipeline. `EXT_SOURCE_*` and other
  backend-only signals stay at population-typical values in this flow, stated explicitly in the
  UI caption.
- **Two real bugs hit and fixed, both worth remembering for future pandas 3.0 / XGBoost work**:
  1. `demo_template_row` was originally saved as parquet; reloading it silently downgraded pandas
     `category` dtype back to plain `str`, which then made XGBoost reject the DataFrame
     (`enable_categorical=True` requires actual category dtype). Fixed by saving via pickle
     (`joblib.dump`) instead — parquet round-trips are not safe for this dtype on the current
     pandas/pyarrow combination.
  2. Worse: **pandas 3.0 silently downgrades a `category` column to plain `str` dtype on ordinary
     scalar assignment** (`row[col] = "some value"`), which is exactly what building a scoring
     row from form inputs does repeatedly. This broke prediction even with the pickle fix, since
     every field the form overwrote un-categorized that column. Fixed by capturing each
     categorical column's exact training-time `CategoricalDtype` once (`demo_category_dtypes.pkl`,
     built by `src/build_demo_assets.py`) and reapplying it via `.astype(dtype)` at the end of
     `build_scoring_row()`. Confirmed via direct scoring test that a "no bureau, no alt-data
     history" applicant now correctly scores higher risk (5.2%) than the identical profile with
     full history (2.6%).
  3. Smaller UI bug caught in browser testing: `str.capitalize()` on the plain-language SHAP
     driver sentences was lowercasing embedded values like `"F"` -> `"f"`. Fixed to only
     uppercase the first character.
- **Verified end-to-end in the actual running app** (not just backend unit tests): logged in as
  both roles, submitted the new-applicant form with default and no-history states (score moved
  4.5% vs 2.4% as expected, decile 5 vs 3), looked up two real sample applicants (thin-file
  low-risk -> green APPROVE at 0.2%; thin-file high-risk -> red DECLINE at 75.5%, matching the
  historical actual outcome), and confirmed the Portfolio Dashboard chart/tables/drift panel
  all render correctly for the Branch Manager role only.
- Added `.claude/launch.json` (`streamlit run app/streamlit_app.py`) so the app can be previewed
  via the dev-server tooling going forward.

**Next:** Final deliverables — `docs/technical_summary.md` and `docs/business_summary.md`.

**Final deliverables (same session) — project complete:**
- Verified every headline number against the actual output tables (`model_comparison.csv`,
  `segment_lift.csv`, `woe_iv_summary.csv`, `feature_manifest.csv`, `decile_table.csv`) before
  writing either document, rather than relying on session memory of the numbers.
- Wrote `docs/technical_summary.md` — full DS/risk-audience write-up covering dataset/fusion
  approach, feature engineering + WOE/IV, the five-model comparison (incl. the Model 1c ablation
  and why it exists), the segment-lift headline finding, SHAP explainability + its comparison to
  WOE/IV, deciling/rank-ordering, drift monitoring (real + simulated stress scenario), the
  champion-challenger simulation, the Streamlit deployment, and six numbered technical
  limitations (disbursed-population scope, the repeat-customer-vs-external-data caveat, no true
  OOT validation, simplified stacking design, fusion's interpretability cost, and the
  retrospective nature of the A/B simulation).
- Wrote `docs/business_summary.md` — plain-language version for a non-technical audience. No
  Gini/KS/SHAP terminology; findings translated to intuitive statements (e.g. "alternative data
  adds the most value exactly where the bureau report has the least to offer," "roughly 1 in 5
  fewer bad loans... or about 14 percentage points more approvals"). Embeds two of the plots
  (decile bad-rate chart, champion-challenger trade-off curve) as the brief specifically asked for
  simple visuals in this document. Carries the same repeat-customer caveat and disbursed-population
  scope limitation from the technical doc, in plain language.
- Updated `README.md` status section to reflect project completion with the headline finding.

**Project status: all 9 stages complete, both final write-ups delivered.** Repo is in a
finished, coherent state: `docs/` has all three write-ups (technical, business, risk-committee
memo), `app/streamlit_app.py` is a working demo, `src/` holds the full reproducible pipeline,
`outputs/` has every supporting table and chart referenced across all documents.
