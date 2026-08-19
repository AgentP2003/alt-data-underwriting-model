# Technical Summary: Bureau + Alternative-Data Fusion Underwriting Model

**Audience:** data science / credit risk technical review. Assumes familiarity with credit-risk
modeling terminology (WOE/IV, Gini, KS, PSI, deciling) and standard ML practice.

**Dataset:** [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) (Kaggle).
**Companion piece:** this project stands alongside a separate, traditional bureau-based
underwriting model built at the author's NBFC role — this one demonstrates the same underwriting
workflow extended to bureau + alternative-data fusion.

---

## 1. Dataset & Fusion Approach

The Home Credit dataset cleanly separates into a **bureau table** (`bureau.csv`,
`bureau_balance.csv` — external credit-bureau-reported lines) and four **alternative/behavioral
tables** (`previous_application.csv`, `installments_payments.csv`, `credit_card_balance.csv`,
`POS_CASH_balance.csv`), all joinable to a common application population
(`application_train.csv`, 307,511 rows) via `SK_ID_CURR` (`SK_ID_PREV` and `SK_ID_BUREAU` for the
sub-tables). `TARGET` is a real, non-proxy label (1 = payment difficulty on early installments of
the loan in question). Base rate: **8.07% bad** (24,825 / 307,511).

Two fusion strategies were built and compared head-to-head, per the project brief:
**(a) feature-level fusion** — one tree model trained on bureau + alternative + core features
together — and **(b) ensemble/stacking** — a separate alternative-data-only model whose score is
logistic-blended with the bureau-only model's score. Both are evaluated against a bureau-only
baseline and an ablation that isolates model-class effects from data effects (Section 5).

Tooling: Python end-to-end (pandas 3.0.5 / numpy 2.4.6 / scikit-learn 1.9.0 / xgboost 3.2.0 /
lightgbm 4.7.0 / shap 0.51.0 / streamlit 1.61.1), no SQL anywhere — all joins/aggregation via
pandas `merge`/`groupby`. Full pinned environment in `requirements.txt`.

## 2. Target & Business Framing — Critical Scope Caveat

`TARGET` is used directly, no proxy needed. However, **`application_train` is Home Credit's
already-disbursed/originated population** — every row is a loan that was actually approved and
funded. There is no reject-inference data; declined applicants do not appear in this dataset at
all. This model should therefore be understood as **re-scoring risk within an already-approved
population to refine an existing approval policy** (tighten/loosen cutoffs, add a manual-review
tier), not as a from-scratch accept/decline decision on an unknown applicant pool. This framing is
carried consistently through every artifact in this project and is the single most important
methodological caveat — see Section 11 for the full discussion.

**Policy population**: both `NAME_CONTRACT_TYPE` values retained (Cash loans 90.5%/8.3% bad,
Revolving loans 9.5%/5.5% bad) as a feature/segment rather than restricting to one product.
`CODE_GENDER == 'XNA'` (4 rows, data artifact) dropped. `DAYS_EMPLOYED == 365243` (18.0% of rows,
mostly pensioners) is a known Home Credit placeholder for "not currently employed" — treated as
missingness-as-signal (`DAYS_EMPLOYED_ANOM` flag + underlying value nulled), not a population
exclusion.

## 3. Feature Engineering & WOE/IV

**199 engineered features** across three buckets (`outputs/tables/feature_manifest.csv`):

| Bucket | Count | Source |
|---|---|---|
| Core (raw application + engineered demographic/interaction) | 137 | `application_train.csv` |
| Bureau | 22 | `bureau.csv` + `bureau_balance.csv` |
| Alternative | 40 | `previous_application`, `installments_payments`, `credit_card_balance`, `POS_CASH_balance` |

Bureau features: utilization/debt ratios, active-vs-closed line counts, overdue amounts,
`bureau_balance`-derived DPD-history aggregates (worst status ever, DPD-month ratio). Alternative
features: prior-application approval/refusal rate and credit-to-application ratio
(`previous_application`), payment punctuality and underpayment ratios
(`installments_payments` — the most direct repayment-behavior signal in the dataset), card
utilization and ATM-drawing share (`credit_card_balance`), DPD ratio and completion rate
(`POS_CASH_balance`). Core: income/obligation ratios, employment/age stability proxies,
region-mismatch and document counts, `EXT_SOURCE_1/2/3` (external scoring-bureau-style fields,
treated as core/bureau-adjacent per the brief's Model 1 definition) plus their mean/std/
missing-count.

**WOE/IV** (Siddiqi convention: WOE = ln(%good/%bad), TARGET==1 is bad;
`outputs/tables/woe_iv_summary.csv`, `outputs/plots/top30_iv_features.png`): of 203 candidate
features, 104 not predictive (IV<0.02), 91 weak (0.02–0.1), 5 medium (0.1–0.3), 2 strong
(0.3–0.5), 1 flagged suspicious (IV>0.5).

| Feature | IV | Bucket | Note |
|---|---|---|---|
| `EXT_SOURCE_MEAN` | 0.608 | core | composite of the 3 sources below — flagged "suspicious," not leakage, just correlated redundancy |
| `EXT_SOURCE_3` | 0.329 | core | strong |
| `EXT_SOURCE_2` | 0.306 | core | strong |
| `EXT_SOURCE_1` | 0.151 | core | medium |
| `BUREAU_DEBT_TO_CREDIT_RATIO_MEAN` | 0.139 | bureau | best standalone bureau feature |
| `EMPLOYED_YEARS` / `DAYS_EMPLOYED` | 0.111 | core | medium |

Best standalone alternative-data features land in the 0.05–0.07 "weak" band individually
(`PREV_CREDIT_TO_APPLICATION_RATIO_MEAN` 0.070, `PREV_REFUSED_RATIO` 0.069, `CC_UTILIZATION_MEAN`
0.064, `INSTAL_LATE_RATIO` 0.062) — expected, and not the real test of alternative data's value
(see Section 5's segment-lift analysis, which isolates the combined/interaction effect that
univariate IV cannot see). WOE monotonicity spot-checked for the top feature in each bucket
(`outputs/plots/top_feature_woe_by_bucket.png`) — clean, monotonic in all three, a standard
scorecard validation check.

## 4. Split & Segment Definition

One fixed 70/15/15 train/valid/test split, stratified by `TARGET`, `random_state=42`
(`data/processed/split_assignment.parquet`), reused across every subsequent stage. Separate from
the Stage 6 out-of-time (OOT) proxy split (no real calendar date available in this dataset — see
Section 9).

**Thin-file segment**: zero bureau records (`BUREAU_LOAN_COUNT` null) — a strict definition,
user-confirmed. **44,020 / 307,511 applicants (14.3%)**, bad rate 10.15% vs. 7.73% for the
full-bureau segment (thin-file is inherently a riskier population, independent of any model).

## 5. Modeling Approach & Comparison

Five models, all evaluated on the same held-out test split (46,127 applicants):

| Model | Description | Gini | KS |
|---|---|---|---|
| **Model 1** | Bureau-only, WOE-binned logistic regression (37 features, `C=0.1`) | 0.505 | 0.383 |
| **Model 1c** *(ablation, not in the original brief)* | Bureau-only, XGBoost, same 37 features as Model 1 | 0.541 | 0.407 |
| Alt-data only | XGBoost, 40 alternative-data features, zero bureau/core input | 0.360 | 0.265 |
| **Model 2a** | Feature-level fusion: XGBoost, all 203 bureau+alt+core features | **0.585** | **0.449** |
| **Model 2b** | Ensemble: Model 1 score + alt-model score, logistic-blended | 0.538 | 0.408 |

**Why Model 1c exists**: comparing Model 1 (logistic) directly against Model 2a (XGBoost) would
conflate two effects — switching model class, and adding alternative data. Model 1c holds model
class fixed (same 37 bureau+core features, XGBoost instead of logistic) so that Model 2a − Model
1c isolates the alternative-data effect cleanly. Model-class switch alone: +0.036 Gini. Adding
alternative data on top: +0.044 Gini (larger than the model-class effect itself).

**Feature-level fusion (Model 2a) outperformed ensemble/stacking (Model 2b)** — 0.585 vs. 0.538
Gini. Trees capture bureau × alternative-data interactions a linear two-score blend cannot. This
is the expected real-world trade-off: fusion wins on raw performance; the ensemble keeps Model 1
fully separate and independently auditable, relevant if bureau-model explainability is a hard
regulatory requirement rather than a preference. A two-stage production policy (bureau model
first, alternative-data model as referral/override logic for borderline scores, or specifically
for the thin-file segment) is a realistic middle path — recommended in `docs/risk_committee_memo.md`.

**Stacking design note**: Model 2b's meta-learner (logistic regression on
`[model1_score, alt_score]`) is fit on the **valid**-split base-learner scores, not train, and
evaluated on test — base learners are fit once on train. This is a simplified two-way-split
alternative to full k-fold out-of-fold stacking, adopted as a deliberate scope trade-off; a
production system would likely use full OOF stacking for a tighter, less variance-prone blend.

**PSI (train vs. test, same-split sanity check, not the Section 9 drift study)**: 0.0003 (Model
1), 0.0007 (Model 2a) — stable in both directions, as expected for a random stratified split.

XGBoost hyperparameters (Model 1c, 2a, and the Model 2b alt-model, all identical):
`max_depth=5, eta=0.03, subsample=0.8, colsample_bytree=0.8, min_child_weight=20, reg_lambda=5.0`,
early-stopped on valid AUC (`num_boost_round=2000`, `early_stopping_rounds=50`). Model 2a's best
iteration: 1401.

## 6. Segment-Level Lift — The Central Finding

Isolating the alternative-data effect from the model-class effect (Model 2a − Model 1c, identical
model type, only the feature set differs), by segment:

| Segment | Model 1 | Model 1c | Model 2a | Alt-only | Incremental Gini from alt data (2a − 1c) |
|---|---|---|---|---|---|
| Full-bureau (85.7% of book, 7.73% bad) | 0.513 | 0.548 | 0.588 | 0.358 | **+0.040** |
| Thin-file (14.3% of book, 10.15% bad) | 0.441 | 0.488 | 0.553 | 0.371 | **+0.065** |

Alternative data adds **~63% more discriminatory lift** exactly where bureau data is weakest
(`outputs/plots/alt_data_lift_by_segment.png`). The alt-only model's own Gini is essentially flat
across segments (0.358 vs. 0.371) — its discriminatory power doesn't depend on bureau-file depth,
which is exactly why it's a useful complement rather than a substitute.

## 7. SHAP Explainability

`shap.TreeExplainer` on Model 2a's booster, 5,000-row test-split sample
(`outputs/plots/shap_global_summary.png`, `shap_global_importance_bar.png`,
`outputs/tables/shap_feature_importance.csv`).

**Global**: `EXT_SOURCE_MEAN` dominates (mean |SHAP| 0.428, ~4x the next feature), direction
consistent with its WOE. **4 of the top 13 features by SHAP are alternative-data**
(`POS_CNT_INSTALMENT_FUTURE_MEAN` #4, `INSTAL_LATE_RATIO` #7, `PREV_CREDIT_TO_APPLICATION_RATIO_MEAN`
#12, `INSTAL_COUNT` #13) — more prominent than their standalone IV ranks suggested.

**SHAP vs. WOE/IV comparison** (explicitly requested by the brief): Spearman rank correlation
across all 203 features = **0.61** — moderate agreement, with an explainable divergence pattern
rather than noise. `EXT_SOURCE_1/2/3` rank #2–4 individually by IV but drop to #11/#18/#19 by
SHAP, because `EXT_SOURCE_MEAN` (their composite) absorbs the model's attention — a
correlation-substitution effect univariate IV cannot detect since it never evaluates two features
jointly. Conversely, several alternative-data features rank *higher* in SHAP than IV — the tree
model found genuine interaction/nonlinear value in them that univariate binning missed. This
directly reinforces Section 6: alternative data's value shows up in combination, not isolation.

**Local explanations** (`outputs/plots/shap_local_examples.png`, four representative applicants —
thin-file/full-bureau × low/high risk): the thin-file high-risk applicant's #2 risk driver is
`PREV_REFUSED_RATIO` (alternative-data) — a concrete individual case of alternative data carrying
real weight precisely where bureau data offers nothing. `explain_applicant_plain_language()`
(`src/shap_explain.py`) powers both this analysis and the Stage 9 Streamlit demo directly, so the
two stay consistent by construction.

## 8. Deciling & Rank-Ordering

Model 2a scores, test split, decile 1 = safest 10% / decile 10 = riskiest 10%
(`outputs/tables/decile_table.csv`). **Rank-ordering is perfectly monotonic**, zero violations:

| Decile | Bad rate | Index vs. 8.07% portfolio avg |
|---|---|---|
| 1 (safest) | 0.91% | 0.11x |
| 5 | 3.71% | 0.46x |
| 6 | 4.60% | 0.57x |
| 9 | 16.13% | 2.00x |
| 10 (riskiest) | 30.57% | 3.79x |

Cumulative gains (`outputs/plots/cumulative_gains.png`): 80% of all bad loans captured within the
riskiest 40% of applicants. **Policy bands** (bad-rate-index thresholds: ≤0.5x → auto-approve,
≥2.5x → auto-decline, else manual-review): auto-approve deciles 1–5 (50% of book, 2.3% bad rate),
manual-review deciles 6–9 (40%, 9.7%), auto-decline decile 10 (10%, 30.6% bad rate, capturing 38%
of all bads in that single decile). Deviates from the brief's illustrative "3/3/2" split
deliberately (that summed to 8, not 10, deciles) in favor of a data-driven cut.

## 9. Drift Monitoring (PSI)

No real calendar-date field exists in this dataset — `SK_ID_CURR` order used as an imperfect OOT
proxy (first 80% = reference, last 20% = "OOT"), on the **full** 307,511-row population (not just
the model-eval test split).

**Real proxy split**: score PSI = **0.0001 (stable)**; 0 of the top-30 SHAP-ranked features
crossed even the 0.10 moderate threshold; bad rate 8.11% (reference) vs. 7.94% (OOT). An honest
null result — `SK_ID_CURR` isn't a genuine time axis, so this behaves close to a random split, not
evidence of drift-resistance in production.

**Simulated stress scenario** (illustrative macro-downturn shock on the OOT cohort — income
compressed ~12%, 15%-subset employment-tenure collapse, `EXT_SOURCE_*` shifted down 0.08, card
utilization +25%, installment lateness +30%; magnitudes illustrative, not calibrated to a real
event): score PSI = **0.105 (moderate — monitor)**, but individual `EXT_SOURCE_*` features
crossed into **"significant — investigate/retrain"** territory (`EXT_SOURCE_2` PSI=0.624,
`EXT_SOURCE_MEAN`=0.371, `EXT_SOURCE_3`=0.255, `EXT_SOURCE_1`=0.190 moderate) while the blended
score alone only registered "moderate." **This is the concrete evidence for checking
feature-level drift, not just score drift** — a model's aggregate score PSI can mask severe,
concentrated drift in its most important individual inputs
(`outputs/plots/drift_psi_summary.png`, `drift_psi_stressed_scenario.png`).

## 10. Champion-Challenger / A-B Simulation

Champion = Model 1 (bureau-only, "current baseline"), Challenger = Model 2a (fused), both scored
on the same test population — a simulated A/B via swap-set analysis on historical data, not a
live randomized test.

- **Trade-off curve** (`outputs/plots/champion_challenger_tradeoff.png`): challenger dominates
  the champion at every approval rate from 5% to 95%.
- **Matched 50% approval rate**: bad rate 2.94% (champion) → 2.31% (challenger), 21.6% relative
  reduction.
- **Matched bad rate** (champion's 2.94%): challenger supports 63.9% approval vs. champion's 50%
  (+13.9pp).
- **Swap-set analysis** (`outputs/plots/champion_challenger_swap_sets.png`): 9.1% of applicants
  swap each direction at the 50% cutoff. Bad rate in "swapped_in" (challenger newly approves) =
  3.09%; "swapped_out" (challenger newly declines) = 6.58% — more than double, the signature of
  directionally correct reclassification, not noise.
- **Illustrative exposure impact**: ~147 fewer bad loans at matched volume; at an assumed 45% LGD
  (explicitly an illustrative assumption, not derived from data) and the approved book's actual
  mean `AMT_CREDIT` (₹681,609-equivalent units), ~45.1M currency units of estimated
  exposure-at-default avoided.

## 11. Technical Limitations & Caveats

1. **Disbursed-population training data, no reject inference.** `application_train` is
   Home Credit's originated/funded population only. This model re-scores risk within an
   already-approved population; it cannot be validated as a from-scratch accept/decline screen on
   a raw applicant pool, and its behavior on currently-declined applicants is unknown.

2. **The "alternative data" is mostly Home Credit's own repeat-customer history, not external
   data.** Of the 44,020 no-bureau-file applicants, 95% (41,820) still have some prior Home
   Credit application/repayment history — only **0.7% of the total population (2,200
   applicants)** is a true blank slate with neither a bureau file nor any internal history. The
   demonstrated segment lift primarily benefits *repeat* thin-file customers; it does not
   demonstrate value for a brand-new applicant with no relationship to any lender, which would
   require genuinely external alternative data (telecom, utility, psychometric) this dataset does
   not contain.

3. **No true time-based validation.** The `SK_ID_CURR`-order OOT proxy is not a genuine time
   axis; the "no drift detected" result in Section 9 should not be read as evidence of real-world
   drift-resistance.

4. **Stacking is a simplified design.** Model 2b's meta-learner is fit on validation-split base
   scores rather than full k-fold out-of-fold predictions — adopted deliberately to keep the
   pipeline tractable; a production stacking implementation should reconsider this.

5. **Fusion (the recommended champion candidate) is materially less interpretable** than the
   WOE-logistic baseline — a 200+-feature gradient-boosted ensemble vs. a scorecard with signed
   coefficients. SHAP mitigates but does not eliminate this gap; if bureau-model auditability is
   a hard regulatory requirement, Model 2b or the two-stage policy in Section 5 are the safer
   paths at a performance cost.

6. **Champion-challenger results are a retrospective simulation**, not a live randomized A/B
   test; illustrative business-impact figures (Section 10) use an assumed LGD, not real loss data.

## 12. Deployment Artifact

`app/streamlit_app.py`: a field-officer console (login/role gating, new-applicant intake form,
existing-applicant lookup, Branch-Manager-only portfolio dashboard) built directly on Model 2a and
`explain_applicant_plain_language()` from Section 7, so the demo's explanations are guaranteed
consistent with this document's SHAP analysis rather than a separate reimplementation. Two
pandas-3.0-specific dtype bugs were found and fixed during build (categorical dtype silently
downgrading on both parquet round-trip and ordinary scalar assignment) — documented in
`logs/project_log.md` for anyone extending this on the same pandas version.

---

*Full chronological build log with every decision and its rationale: `logs/project_log.md`.
Decision summary for quick reference: `CLAUDE.md`. Risk-committee-facing recommendation:
`docs/risk_committee_memo.md`. Plain-language version of this document: `docs/business_summary.md`.*
