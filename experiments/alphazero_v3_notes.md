# AlphaZero v3 ship notes

## What completed (this ship)

1. **Search-aligned data scale (local CPU)**
   - Soft-MCTS teacher (az, `CABT_BUDGET_CAP=0.15`): **280** games → **3916** rows, **2636** soft visit hits (`rl/data/traj_mcts_v3.npz`)
   - Iterative self-play soft targets: **160** games → **2162** rows, **1466** soft hits (`traj_iter_v3.npz`)
   - Retained v2 soft sources (`traj_mcts_v2` + `traj_iter_v2`) and **downsampled** heur to **5000** rows
   - Combined via `rl/combine_traj.py`: **13033** rows · soft_src **8033 (61.6%)** · soft_pi_est **5428 (41.6%)**
   - Soft visit-π share **41.6%** vs v2 **7.6%**
2. **Local retrain (JAX CPU)** — GPU kernel not used for ship weights
   - `train_az.py` / JAX path · **55** epochs on `traj_combined_v3.npz`
   - Arch unchanged **128 / 64 / 48** · `phase=C_lite_soft_pi`
   - Best val hard-acc **0.880** · `trained_steps=645150` · device `jax-cpu` · wall ~35s
3. **GPU kernel path**
   - Dataset/layout + self-contained traj embed hardened; kernel status **COMPLETE**
   - Torch CUDA on P100 unusable → **CPU fallback** train also finished (best_acc ~0.870) — **not shipped** (local JAX weights preferred / already gated)
4. **Integration unchanged defaults**
   - Prior blend **0.75**, value blend **0.55**, belief **OFF**, Water Mega deck
5. **Local gates**
   - `verify_submission`: **PASS**, 4 games, 0 INVALID/TIMEOUT/ERROR
   - H2H vs **our** az v2 ref (`agents/az_v2_ref`) N=30: **20–10** (66.7%, Wilson CI crosses 50% → inconclusive)
   - H2H vs **our** heuristic N=24: **14–10** (58.3%, inconclusive) — not clearly worse → ship
6. **Backup**: `submission/submission_az_v2.tar.gz` + `agents/az/policy_weights_v2_backup.json` (+ `policy_v2_backup.pt`)

## Package

| Item | Value |
|------|-------|
| Size | **~2.16 MiB** (≪ 197.7 MiB) |
| Weights | `trained_steps=645150`, rows=13033, arch 128/64/48 |
| Belief | OFF |

## Train stats (shipped weights)

| Item | Value |
|------|-------|
| Data | soft majority mix (mcts/iter v2+v3 + heur≤5k) |
| Rows | **13033** (soft_pi_est **41.6%**) |
| Epochs | **55** |
| Arch | **128 / 64 / 48** |
| Device | **jax-cpu** (ship) |
| Val hard-acc | **~0.880** best |
| `trained_steps` | **645150** |
| weight L1(W1) | **424.9** |

## Submission

- Competition: `pokemon-tcg-ai-battle`
- Message: az v3 Phase C soft-majority mix (41.6% soft-pi) + scaled ISMCTS data; belief OFF Water Mega
- **Primary ref: `55412150`** · **publicScore: `600.0`** (COMPLETE)
- Earlier same-day duplicate: `55411823` · `533.4` (COMPLETE; treat as noise / duplicate slot)

### Score comparison (OUR baselines only)

| Run | Ref | publicScore (cited / API) |
|-----|-----|---------------------------|
| Prior account best | 55299656 | **769.2** |
| az v1 ship-time | 55403506 | **600** (API later drifted) |
| az v2 ship notes | 55404248 | **583.6** (API later showed **365.6** — drift) |
| **az v3 (this)** | **55412150** | **600.0** |
| az v3 duplicate | 55411823 | 533.4 |

Deltas vs **our** cited baselines (not competitors):
- vs az v2 **583.6**: **+16.4**
- vs az v1 **600**: **0**
- vs peak **769.2**: **−169.2**

Do not over-read one ladder point (±70–150 noise).

## Still open / next

- Real **GPU** train (P100 torch sm_60 mismatch) — need compatible torch or T4/newer accelerator
- Full closed-loop Phase C (multi-iter self-play), not one soft-majority retrain
- Blend prior/value A/B with local Wilson gates before touching ladder again
- Larger-N h2h vs our v7 / Aug-6 (N≥200) still unmeasured
- Belief stays OFF unless gated win
- Climb toward **1000+** still needs stronger search + possibly deck/search beyond imitation

## Paths touched

- `agents/az/policy_weights.json`, backups under `agents/az/*_v2_backup*`
- `rl/gen_trajectories.py` runs → `rl/data/traj_*_v3.npz`, `traj_combined_v3.npz`
- `rl/combine_traj.py`, `rl/train_az.py`, `rl/upload_kaggle_dataset.py`
- `notebooks/alphazero_train/alphazero_train.py` (self-contained / CUDA fallback)
- `submission/submission.tar.gz`, `submission/submission_az_v2.tar.gz`
- `experiments/alphazero_v3_notes.md` (this file)
- research canvas `az-ismcts-pipeline-dashboard.canvas.tsx`
