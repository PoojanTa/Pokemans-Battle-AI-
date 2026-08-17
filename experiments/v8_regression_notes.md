# v8 regression diagnosis (Kaggle 55376782)

**Kaggle:** ref `55376782` COMPLETE, publicScore **360.9** (listed as 370.9 in brief; CLI shows 360.9).  
Prior Aug-6 actives still show **754.1**. Daily submits preserved — **no new submit**.

## Diagnosis

| Factor | Finding |
|--------|---------|
| Deck | `agents/v8/deck.csv` == `agents/v7/deck.csv` (Water Mega). |
| Packaging | Archive had all sibling modules + `templates/`; no `policy_weights.json`. Verify PASS under exec-without-`__file__`. |
| RL stub | Inert without weights; now also requires `CABT_RL_PRIOR=1`. Not the regression. |
| Heuristics / ISMCTS | Constants and `choose_action` / leaf eval match v7 (whitespace-only drift). |
| Belief templates | **Highest-likelihood behavioral delta.** Match threshold was **≥1 Pokémon id** → full 60-card archetype fill. Shipped templates: hard-coded Grimm/Tusk + CSV duplicates + **own `water_mega.csv`**. |

Belief is a double-edged sword:

- **Correct match (Grimm):** helps search (see local A/B below).
- **Weak / wrong match:** poisons determinization (full wrong 60-card prior). Ladder diversity makes this the main regression risk vs observation-driven v7 priors.
- Modular imports themselves look solid locally (exec + verify).

Secondary local-eval bug fixed in `scripts/h2h.py`: loading a monolithic opponent used to overwrite modular `heuristics._OUR_DECK`.

## Fixes landed in `agents/v8`

1. **`CABT_BELIEF` default OFF** — observation prior (= v7) unless `CABT_BELIEF=1`.
2. When enabled: **`CABT_BELIEF_MIN_OVERLAP` default 2**; skip own-deck templates unless `CABT_BELIEF_ALLOW_OWN=1`.
3. **`CABT_RL_PRIOR` default OFF** — weights never apply unless explicitly enabled.
4. Packaged to `submission/submission.tar.gz`; previous ship archived as `submission/submission_v8.tar.gz`.

## Local A/B (`CABT_BUDGET_CAP=1.2`)

| Matchup | N | Result | Notes |
|---------|---|--------|-------|
| v8 belief-off vs v7 (mirror) | 40 | **17–23 (42.5%)** Wilson [28.5%, 57.8%] | 0 INVALID; **not ≥55%** |
| v8 shipped-belief vs v7 (mirror) | 24 | **11–13 (45.8%)** | Own-deck template + overlap=1 |
| v8 belief-on vs Grimm opp | 20 | **9–11 (45%)** | Same seeds as next row |
| v8 belief-off vs Grimm opp | 20 | **5–15 (25%)** | Belief **helps** when archetype matches |
| verify_submission | 4 | PASS | 0 INVALID/TIMEOUT/ERROR |

## Ship / no-ship

**NO SHIP.** Mirror vs v7 is inconclusive-to-slightly-worse; does not clear ≥55% @ N≥40.

## Recommendation

1. **Keep the Aug-6 754.1 submission active** (do not burn a slot on parity). Treat 360.9 as a bad active to age out.
2. If you must replace the 360 slot: resubmit **`submission/submission_v7.tar.gz`** (known good), not an unproven v8/v9.
3. Next experiment: paired gauntlet with `CABT_BELIEF=1` + `MIN_OVERLAP=2` (no own-deck) vs belief-off before considering re-enable.
4. Clean up scratch dirs `agents/_tmp_grimm_opp`, `agents/_tmp_tusk_opp` when done.
