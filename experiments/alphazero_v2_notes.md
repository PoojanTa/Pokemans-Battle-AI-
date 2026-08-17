# AlphaZero v2 ship notes

## What completed (this ship)

1. **Scaled training data** (local CPU; Kaggle GPU kernel still ERROR / unused)
   - Heuristic teacher: **1000** games → **15600** rows (`rl/data/traj_heur_v2.npz`)
   - ISMCTS soft targets (az teacher, `CABT_BUDGET_CAP=0.15`): **60** games → **826** rows, **558** soft visit hits (`traj_mcts_v2.npz`)
   - Iterative self-play after interim weights (`budget=0.18`): **80** games → **1129** rows, **772** soft hits (`traj_iter_v2.npz`)
   - Combined: **17555** decision rows (vs v1 **3216**)
2. **Phase C Lite**
   - `search_ismcts.LAST_VISIT_PI` / `last_visit_pi()` records root visit distribution
   - `gen_trajectories.py --soft-mcts` stores `teacher_pi`
   - `train_az.py` soft CE against visit-π (falls back to one-hot)
   - One iterative collect→retrain loop with updated net in the loop
3. **Net enlarge (still tiny CPU)**
   - Trunk **48→128→64**, policy hidden **48** (was 64/48/32)
   - Pure-Python `net.py` loads dims from JSON
4. **Integration unchanged defaults**
   - Prior blend **0.75**, value blend **0.55**, belief **OFF**, Water Mega deck
5. **Local gate**
   - `verify_submission`: **PASS**, weights load OK (`trained_steps=790000`), 0 INVALID
   - Full-budget self-play worst wall ~177s (ISMCTS engaged)
   - H2H vs heuristic N=24: **13–11** (54.2%, inconclusive CI) — not clearly worse → ship
6. **Backup**: `submission/submission_az_v1.tar.gz` + `agents/az/policy_weights_v1_backup.json`

## Package

| Item | Value |
|------|-------|
| Size | **~2.15 MiB** (≪ 197.7 MiB) |
| Top-level | main.py, deck.csv, cg/, encode/net/rl_prior/search_ismcts/heuristics/belief, policy_weights.json, policy.pt, templates/ |

## Train stats (final weights)

| Item | Value |
|------|-------|
| Data | heur 1000g + mcts 60g + iter 80g |
| Rows | **17555** |
| Epochs | **50** (final retrain; interim 60ep on heur+mcts) |
| Arch | **128 / 64 / 48** |
| Device | CPU |
| Val hard-acc | **~0.90** (soft targets → lower than v1 hard-CE 0.888 is expected differently) |
| `trained_steps` | **790000** |
| weight L1(W1) | **814.4** |

## Submission

- Competition: `pokemon-tcg-ai-battle`
- Message: az v2 Phase C Lite soft ISMCTS visit targets + scaled data + larger net
- **Ref: `55404248`**
- **publicScore: `583.6`** (COMPLETE)

### Score comparison

| Run | Ref | publicScore |
|-----|-----|-------------|
| Prior account best | 55299656 | **769.2** |
| az v1 (ship notes said 600; API later showed 529.7→441.9) | 55403506 | **441.9** (current API) |
| **az v2 (this)** | **55404248** | **583.6** |

Delta: **+53.6 vs claimed v1 600** is −16.4; **vs current API v1 441.9** is **+141.7**; still **−185.6 vs ~769** best.

## Still open / next

- Kaggle GPU kernel `pokemon-tcg-alphazero-train` still **ERROR** — fix dataset layout / deps for larger scale
- More MCTS-budget teacher games (200–500) and/or stronger v7 teacher without starving ladder time
- Optional blend A/B (don't jump to 100% net without local gate)
- Belief stays OFF unless gated win
- Climb toward **1000+** still requires stronger search-aligned data + possibly deck/search tuning beyond imitation

## Paths touched

- `agents/az/search_ismcts.py`, `net.py`, `policy_weights.json`, `policy.pt`
- `rl/gen_trajectories.py`, `rl/train_az.py`, `rl/model_def.py`, `rl/data/traj_*_v2.npz`
- `experiments/alphazero_v2_notes.md` (this file)
- `submission/submission.tar.gz`, `submission/submission_az_v1.tar.gz`
