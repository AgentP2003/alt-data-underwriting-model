# Risk Committee Memo: Bureau + Alternative-Data Underwriting Model

**To:** Credit Policy & Risk Committee
**From:** Risk Modeling
**Re:** Recommendation to pilot a fused bureau + alternative-data underwriting model
**Population:** Home Credit consumer lending book (Cash + Revolving loans)

---

## 1. Recommendation

Pilot **Model 2a (bureau + alternative-data fusion)** as a challenger to the current bureau-only
underwriting model, starting with a **champion-challenger rollout** rather than a full cutover.
At a matched approval rate, the fused model reduces bad rate by **21.6%**; at a matched bad rate,
it supports **13.9 percentage points more approvals**. The lift is not evenly spread — it is
**largest for applicants with no bureau file** (44,020 applicants, 14.3% of this book), which is
exactly the segment a bureau-only model is weakest on and where growth is hardest to underwrite
safely today.

We recommend a **two-stage policy** rather than an immediate full replacement: keep the current
bureau-only model as the primary decision engine for applicants with a full bureau file (where
its performance is close to the fused model's), and route bureau-thin/no-bureau applicants to the
fused model, which is precisely where it adds the most value and where the current model has the
least to offer. This also limits regulatory/explainability exposure to the segment where the
trade-off is clearly worth it.

## 2. Model Performance Summary

Five models were built and compared on a common held-out test population (46,127 applicants,
8.07% overall bad rate):

| Model | Description | Gini | KS |
|---|---|---|---|
| Model 1 | Bureau-only, WOE-binned logistic regression (**current-style baseline**) | 0.505 | 0.383 |
| Model 1c | Bureau-only, XGBoost (ablation — isolates model-class effect) | 0.541 | 0.407 |
| Alt-data only | XGBoost, zero bureau/demographic input | 0.360 | 0.265 |
| **Model 2a** | **Fused XGBoost, bureau + alternative + core (recommended)** | **0.585** | **0.449** |
| Model 2b | Ensemble: bureau model + alt model, logistic-blended | 0.538 | 0.408 |

**Two model-building choices worth the committee's attention:**
- **Feature-level fusion (2a) outperformed ensemble/stacking (2b)** on this data (0.585 vs. 0.538
  Gini). Fusion is the stronger performer; the ensemble keeps the bureau model fully separate and
  auditable, which matters if bureau-model explainability is a hard regulatory requirement rather
  than a preference. We are recommending fusion for the pilot but flag this as a decision the
  committee should weigh in on if audit requirements are stricter than currently assumed.
- The alt-data-only model is genuinely predictive **on its own, with zero bureau or demographic
  input** (Gini 0.360) — this is the clearest evidence that the behavioral signal is real and not
  just riding on correlation with bureau/demographic features already captured elsewhere.

## 3. Segment Impact — Why This Matters Most for Thin-File Applicants

Isolating the alternative-data effect from the model-class effect (Model 2a minus Model 1c — same
model type, only the feature set differs) shows:

| Segment | Incremental Gini from alternative data |
|---|---|
| Full-bureau applicants (85.7% of book) | +0.040 |
| **No-bureau-file applicants (14.3% of book)** | **+0.065** |

Alternative data adds **~63% more discriminatory lift** exactly where the bureau-only model has
the least to work with. This is the central finding of the project and the primary business case
for the pilot: it is not just "a better model," it is specifically a way to safely extend
underwriting into a segment the current model can't discriminate well within.

## 4. Proposed Cutoffs

Based on Model 2a's score deciles on the test population (decile 1 = safest, decile 10 =
riskiest; rank-ordering confirmed perfectly monotonic, no violations):

| Policy band | Deciles | % of applicants | Bad rate | vs. portfolio avg (8.1%) |
|---|---|---|---|---|
| Auto-approve | 1-5 | 50% | 2.3% | 0.28x |
| Manual review | 6-9 | 40% | 9.7% | 1.2x |
| Auto-decline | 10 | 10% | 30.6% | 3.8x |

The single riskiest decile alone captures **38% of all bad loans** in the test population. These
bands are a starting proposal for the pilot; final cutoffs should be re-tuned against the
committee's current risk appetite and approval-volume targets before go-live.

## 5. Expected Portfolio Impact (Champion-Challenger Simulation)

Simulated on the same held-out population, comparing the current bureau-only model (champion)
against Model 2a (challenger) at a matched 50% approval rate:

- **Bad rate**: 2.94% (champion) -> 2.31% (challenger) — a 21.6% relative reduction
- **Or, holding bad rate fixed** at the champion's 2.94%: the challenger supports a 63.9%
  approval rate vs. the champion's 50% — **+13.9 points more approvals at the same risk level**
- **Swap-set check** (the diagnostic that validates this isn't just noise): of the 9.1% of
  applicants whose decision flips, those the challenger newly *approves* run a 3.1% bad rate,
  while those it newly *declines* run a 6.6% bad rate — more than double. The model is making
  directionally correct calls, not randomly reshuffling decisions.
- **Illustrative exposure impact**: ~147 fewer bad loans in the approved book at matched volume;
  at an assumed 45% loss-given-default (an illustrative assumption, not derived from this data)
  and the book's actual average credit amount, this is roughly **45.1M currency units of
  estimated exposure-at-default avoided**. A real portfolio $ estimate would require actual
  LGD and exposure data from Finance, not this placeholder assumption.

## 6. Key Risks & Limitations

1. **This model re-scores an already-approved population, not raw applicants.** The training
   data is Home Credit's *disbursed* loan book — every row was already approved and funded in
   reality. There is no reject-inference data. This model should be understood as **refining an
   existing approval policy** (tightening/loosening cutoffs, adding a review tier), not as a
   from-scratch accept/decline decision on unknown applicants. It does not tell us how it would
   treat people currently being declined.

2. **The "alternative data" here is mostly Home Credit's own repeat-customer history, not
   external data.** Of the no-bureau-file segment, 95% still have some prior Home Credit
   application/repayment history (previous loans, installment payments, card or POS usage) — only
   **0.7% of the total population is a true blank slate** with neither a bureau file nor any
   internal history. This means the lift demonstrated here mainly benefits *repeat* thin-file
   customers. It does **not** demonstrate what would happen for a brand-new applicant with no
   bureau file and no prior relationship with Home Credit at all — that would require genuinely
   external alternative data (telecom, utility, psychometric, etc.), which this dataset doesn't
   contain. This is the single most important caveat for anyone reading the "alternative data"
   framing at face value.

3. **No real time-based validation was possible.** The dataset has no calendar date field, only
   relative day offsets. A proxy out-of-time split (using applicant ID ordering) showed no
   meaningful drift, but this is expected given the proxy isn't a genuine time axis — it is not
   evidence the model is drift-resistant in production. Real deployment needs a live monitoring
   period with actual dates before drift behavior is known.

4. **Fusion is less interpretable than the current WOE-logistic model.** Model 2a is a
   200+-feature gradient-boosted tree ensemble; SHAP explanations are provided (and power the
   Streamlit field-officer tool) but this is a materially different explainability posture than a
   scorecard with signed coefficients. If bureau-model auditability is a hard regulatory
   requirement rather than a preference, the ensemble variant (Model 2b) or the two-stage policy
   in Section 1 are the safer paths, at a performance cost.

5. **The champion-challenger comparison is a retrospective simulation on historical data**, not a
   live randomized A/B test. Real-world approval behavior can differ once a policy is actually
   deployed (e.g. applicant behavior adapts, operational friction differs by decision path).

## 7. Monitoring Plan (if piloted)

- **Score PSI**, monthly: 0.10-0.25 -> increase monitoring cadence and pull a manual review
  sample, no automatic action; >=0.25 -> trigger a formal model review.
- **Feature-level PSI on the top model drivers** (`EXT_SOURCE_*`, bureau debt-to-credit ratio,
  key alternative-data ratios), monthly, in addition to score PSI. A stress-test simulation this
  quarter showed aggregate score PSI can register only "moderate" (0.10) while individual driver
  features are already at "significant, investigate/retrain" levels (PSI up to 0.62) — **any
  single top-driver feature crossing 0.25 should trigger a review regardless of the blended score
  PSI**, since the aggregate can mask concentrated drift in the model's most important inputs.
- **Bad-rate (concept) drift**, monthly: tracked independently of PSI, since population shape can
  stay stable while the model's relationship to actual repayment outcomes shifts.
- **Quarterly full revalidation**: Gini/KS/decile rank-ordering on the most recent quarter's
  outcomes, segment-level performance (thin-file vs. full-bureau) checked separately so any
  degradation specific to the segment this model is meant to help doesn't get averaged away.

---

*Full technical methodology, feature engineering, and validation detail: `docs/technical_summary.md`.
Plain-language business summary: `docs/business_summary.md`.*
