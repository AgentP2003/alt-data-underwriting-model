# Business Summary: Using Alternative Data to Lend More Safely to Thin-File Customers

**Audience:** business stakeholders, recruiters, risk committee members — no technical or data
science background assumed. This is the plain-language version of the full project;
the technical version (with all supporting numbers and charts) is `docs/technical_summary.md`.

---

## The problem

When a customer applies for a loan, the traditional way to judge their risk is to check their
**credit bureau record** — their history with other lenders. That works well for customers who
have borrowed before. But a large share of applicants — new-to-credit customers, younger
applicants, people who've mostly used cash — have **little or no bureau history**. Lenders can't
tell much about these applicants from a bureau report alone, so they either get declined by
default, priced conservatively, or approved on guesswork.

In this dataset, that "thin-file" group is **about 1 in 7 applicants (14%)** — not a niche
edge case, a meaningful slice of the customer base.

## Why alternative data matters

**"Alternative data"** means looking beyond the bureau report at other signals a lender already
has or can reasonably collect: how a customer has paid past installments, whether they've applied
for credit before and been approved or refused, how they use a credit card, how they've handled
point-of-sale financing. None of this requires a bureau file. It's a record of behavior, not a
credit-bureau score.

The core question this project set out to answer: **does this kind of data actually help tell
good customers from risky ones — and does it help most exactly where the bureau report is
weakest?**

## What we built

We built and compared several underwriting models on the same group of past customers:

1. **A traditional model** — using only bureau data and basic application details (income, loan
   amount, employment, etc.). This represents "underwriting as usual."
2. **A combined model** — the traditional inputs *plus* the behavioral/alternative signals
   described above, blended together into one model.
3. **A "behavior-only" model** — using *only* the alternative signals, with no bureau data and no
   income/demographic details at all, just to prove the behavioral data has real value on its own.

All models were tested on the same held-out group of customers whose actual repayment outcome we
already know, so we could check which model actually predicted risk better.

## What we found

**The combined model is meaningfully better at telling good and bad customers apart than the
traditional bureau-only model** — and the improvement is not evenly spread. It is **noticeably
larger for the thin-file group** than for customers with a full bureau history. In plain terms:
*alternative data adds the most value exactly where the bureau report has the least to offer.*
That's the headline finding of this project.

We also found that the "behavior-only" model — with zero bureau data and zero income/demographic
information — was still clearly able to separate lower-risk from higher-risk customers on its
own. That's strong evidence the behavioral signal is real, not just a stand-in for information the
bureau model already captures.

**One important honesty check we ran**: of the thin-file customers with no bureau record, 95%
still had *some* prior history with this specific lender (a past loan, past card use, etc.) — only
a small sliver (under 1% of the whole customer base) were truly first-time customers with no
history anywhere. This means what we've demonstrated mainly helps **returning customers who
happen to lack a bureau file**, not walk-in strangers with zero history of any kind. Extending
this to brand-new customers would need genuinely external data sources — telecom or utility
payment history, for example — which this dataset doesn't include. We think it's important to say
this plainly rather than overclaim.

## What this supports: a three-tier approval decision

Rather than a flat approve/decline, the model naturally sorts customers into a risk ranking that
translates into three tiers:

- **Auto-approve** — the safest half of applicants, whose actual risk of default came in around a
  quarter of the overall portfolio average.
- **Manual review** — a middle group where a human underwriter's judgment adds the most value.
- **Auto-decline** — the riskiest tier, roughly 1 in 10 applicants, running nearly 4x the
  portfolio's average risk. This small group alone accounts for well over a third of all the bad
  loans in the entire test population.

This ranking held up cleanly and consistently across the full risk spectrum, not just at one
cutoff point — see the chart below.

![Bad rate by risk decile](../outputs/plots/decile_bad_rate.png)

## Expected business impact

We ran a head-to-head simulation: if the bank had been using the new combined model instead of
the traditional one, on the same set of real historical applicants, what would have changed?

- **Same number of approvals, lower risk**: at the same approval volume, the new model would have
  resulted in roughly **1 in 5 fewer bad loans** in the approved book.
- **Same risk, more approvals**: alternatively, holding the risk level exactly where it is today,
  the new model would support **about 14 percentage points more approvals** — meaningful growth
  without taking on more risk.
- We double-checked this wasn't a fluke: among the specific customers where the two models'
  decisions actually disagreed, the ones the new model *newly approved* had a real-world default
  rate less than half that of the ones it *newly declined*. The model isn't randomly reshuffling
  decisions — it's making the right calls on the cases that matter most.

![Champion vs. challenger trade-off](../outputs/plots/champion_challenger_tradeoff.png)

## Important caveats

- **This is not yet a full replacement for reject decisions.** The historical data available only
  covers customers who were already approved and funded. It tells us how to fine-tune who gets
  approved, on what terms, or flagged for review among people similar to those already being
  lent to — it does not yet tell us how the model would behave on people the bank currently turns
  away. That would need a separate study.
- **This mainly helps returning customers**, as explained above — not brand-new applicants with
  zero history anywhere.
- **Ongoing monitoring is required.** Customer behavior and economic conditions shift over time.
  We built and tested a monitoring plan (checking whether the model's inputs and outputs stay
  "normal" over time) and stress-tested it against a simulated downturn scenario — the framework
  correctly identified a meaningful shift, which is exactly what it should do before a real
  problem shows up in delinquency numbers months later.

## Bottom line

Alternative behavioral data is a genuine, usable signal for underwriting — not a replacement for
bureau data, but a real complement, and one that pays off most specifically for the thin-file
segment lenders most want to safely grow into. We recommend a **phased pilot**: keep the current
bureau-based approach for well-established customers, and route thin-file/no-bureau applicants to
the new combined model, where the case for it is strongest and the risk of the change is most
contained.

---

*Full technical detail, all supporting figures, and modeling methodology: `docs/technical_summary.md`.
Risk-committee-ready recommendation memo: `docs/risk_committee_memo.md`.*
