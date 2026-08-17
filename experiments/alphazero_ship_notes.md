# AlphaZero ship notes

## Architecture

- **Base**: `agents/az` forked from v8 world-model ISMCTS (belief templates **OFF** by default).
- **Encoder** (`encode.py`): fixed dense tensors — `STATE_DIM=48`, `ACTION_DIM=24` (board diffs, HP/energy, hand bag, option-type one-hots, heuristic prior channel). Legal actions only (masking by construction).
- **Network** (`net.py` / `rl/model_def.py`): tiny MLP policy+value
  - trunk: 48→64→48 ReLU
  - value: tanh head
  - policy: per-legal-action MLP on `[h ‖ a_feat]` → logit → softmax
- **Inference**: pure-Python matmul (no torch at eval). Weights in `policy_weights.json`.
- **ISMCTS integration**:
  - PUCT priors from `rl_prior.action_prior` = blend(heuristic, π_θ) with `CABT_AZ_PRIOR_BLEND` default **0.75**
  - Leaf values from `blend_leaf_value` with `CABT_AZ_VALUE_BLEND` default **0.55**
  - Heuristic fallback if weights missing/corrupt
- **Deck**: Water Mega ship deck (`deck.csv` + `templates/`).

## Training

| Item | Value |
|------|-------|
| Phase A | `rl/gen_trajectories.py` — heuristic teacher self-play |
| Games | **200** (`--fast`, `CABT_BUDGET_CAP=0.10`) |
| Rows | **3216** decision tuples → `rl/data/traj.npz` |
| Phase B | `rl/train_az.py` — CE (teacher action) + Huber (episode outcome ±1) |
| Epochs | **30** |
| Device | CPU (local); GPU kernel pushed for scale-up |
| Val acc | **0.888** (epoch 30) |
| `trained_steps` | **86850** |
| Weight L1(W1) | **387.4** (nonzero) |
| Artifacts | `agents/az/policy_weights.json`, `agents/az/policy.pt` |

### Kaggle GPU

- Dataset: https://www.kaggle.com/datasets/poojankumartandel/pokemon-tcg-az-train
- Kernel: https://www.kaggle.com/code/poojankumartandel/pokemon-tcg-alphazero-train (`enable_gpu: true`)
- Local script/notebook entry: `notebooks/alphazero_train/alphazero_train.py`
- Scale-up: set `AZ_GAMES=500+`, `AZ_EPOCHS=60`, attach dataset, Save & Run All on GPU; copy `/kaggle/working/policy_weights.json` into `agents/az/` and re-package.

## Package / verify

- Package: `python scripts/package_submission.py --agent-dir agents/az --out submission/submission.tar.gz`
- Size: **~2.03 MiB** (≪ 197.7 MiB)
- Top-level: `main.py`, `deck.csv`, `cg/`, `encode.py`, `net.py`, `rl_prior.py`, `search_ismcts.py`, `heuristics.py`, `belief.py`, `policy_weights.json`, `policy.pt`, `templates/`
- Verify: **PASS** — 2 self-play games, 0 INVALID/TIMEOUT/ERROR; `weights load: OK (trained_steps=86850)`; worst wall ~138s (ISMCTS engaged, overage consumed).

## Submission

- Competition: `pokemon-tcg-ai-battle`
- **Ref: `55403506`**
- **Public score: `600.0` at ship time** (API later showed 529.7 / 441.9 as board recalculated)
- Message: az AlphaZero prior+value on v8 ISMCTS, Water Mega, belief OFF
- Compare: v8 stub belief-on ship scored 532.5; prior best on account ~769.2

## Superseded by v2

See `experiments/alphazero_v2_notes.md` — Phase C Lite + scaled data ship **ref `55404248` publicScore `583.6`**.

## Kaggle GPU kernel

- First push errored: dataset nested `agents.zip`/`rl.zip` not auto-expanded; notebook now unzips into `/kaggle/working/repo`.
- Re-push after this fix to scale Phase A/B on GPU; local CPU weights already shipped in the submission above.

## Paths changed

- `agents/az/*` (new agent)
- `rl/model_def.py`, `rl/gen_trajectories.py`, `rl/train_az.py`, `rl/upload_kaggle_dataset.py`
- `notebooks/alphazero_train/*`
- `scripts/package_submission.py` (ship weights)
- `scripts/verify_submission.py` (WDAC-safe cg + weight assert)
- `experiments/alphazero_ship_notes.md` (this file)
