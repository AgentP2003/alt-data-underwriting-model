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
