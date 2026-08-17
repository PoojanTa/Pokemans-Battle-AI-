# today-v1 / agents/v8 — ship notes

## Deck choice

**Keeping the Water Mega (Mega Abomasnow / Kyogre) constructed ship deck** from
`agents/v7/deck.csv`.

The Rising Tide notebook’s Alakazam list is a coherent archetype, but its policy
is a large deck-specific heuristic (`heuristic_scores` with Abra-line / hand-size
damage / Rare Candy / stadium logic). Porting that into the v7 world-model would
be a separate project; running Alakazam under Water-Mega scoring would misplay
the deck. Local session results also failed to clear the ship deck on deck-only
A/Bs (`v7_basics`, `v7_w6a/b`). Belief templates still help against foreign
archetypes while we keep a policy that can actually play its own list.

## Architecture

Modular agent under `agents/v8/`:

| File | Role |
|------|------|
| `main.py` | Thin `agent(obs_dict)` entry; syncs `heuristics._OUR_DECK` |
| `heuristics.py` | v7 world model: scoring, text-damage, expectimax fallback |
| `belief.py` | Archetype templates + `_sample_hidden`-style opponent fill |
| `search_ismcts.py` | Adaptive ISMCTS (PUCT, root guard, search_release/end) |
| `rl_prior.py` | Optional tiny prior; fail-safe to heuristic priors |
| `deck.csv` | Ship Water Mega list |
| `templates/` | Grimm / Great Tusk / water_mega CSV priors |

Packaging (`scripts/package_submission.py`) copies all non-`_` `*.py`, optional
`policy_weights.json`, and `templates/` to the archive top level next to
`main.py` / `deck.csv` / `cg/` so Kaggle `exec(main.py)` can `import belief`.

## Belief templates

Hard-coded Grimm + Great Tusk lists from the Rising Tide notebook, plus any
`templates/*.csv` (60 IDs). Opponent Pokemon overlap ≥ 1 selects the best
template for hidden-card sampling. Own-deck fill keeps v7’s energy-pad fix
(`CABT_V7_FILL`).

## RL prior stub

`rl_prior.action_prior` tries `policy_weights.json` (JSON only, no pickle).
Supported toy format: `{"version": 1, "bias": {"0": 1.2, ...}}`. Missing or
invalid weights → v7 heuristic prior. No torch/numpy at import.

### Training later

1. Log self-play `(features, legal_mask, action)` (see `experiments/gen_selfplay.py`).
2. Fit a tiny net / linear map → export JSON weights next to `main.py`.
3. Optionally extend `rl_prior.score_action` for real feature vectors; keep the
   try/except fail-safe.

## Eval constraints (remembered)

2 vCPU, no GPU, ~600s overage, single-thread cg, archive ≤ 197.7 MiB, strip BOM
before package, verify via `scripts/verify_submission.py` (exec without `__file__`).
