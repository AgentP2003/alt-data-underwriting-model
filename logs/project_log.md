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
