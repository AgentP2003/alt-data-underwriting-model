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
