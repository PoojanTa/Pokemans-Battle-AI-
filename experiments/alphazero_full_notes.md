# AlphaZero Full notes (v6)

Date: 2026-08-13. Competition: `pokemon-tcg-ai-battle`. Belief **OFF**. Deck: Water Mega.

## Mandate outcome

Full AlphaZero closed loops run end-to-end. Net **enabled by default** after local gate pass.
Do **not** ship a known-losing net — gate flipped from v5’s 10–22 loss to a win.

## Loops completed

| Loop | Data | Train | Gate highlight |
|------|------|-------|----------------|
| L1 | HB teacher 200g @1.0–1.2s (`traj_hb_l1`+`l1b`), **100% soft src**, soft-π **65.2%** | jax-cpu 60ep, v_corr **0.501** | net-on **18–14** then **14–18** → **32–32** @ N=64 (parity; was 10–22) |
| L2 | L1 + more HB + shallow SP @0.6s (± heur 1200) | several mixes | soft-only L2s **17–23** — SP poisoned; rejected |
| L3 | All HB teacher only 420g (`l1+l1b+l2t+l3`), soft-π **65.3%** | jax-cpu 80ep | base L3 weaker val than L1 |
| **L3f (shipped)** | L3 filtered to soft rows with max(π)<0.92 → **3688** rows | jax-cpu 90ep, value_w=1.5, **v_corr=0.584** | **24–16 (60%)** + confirm **18–14 (56%)** → **42–30 (58.3%) @ N=72** |

Self-play at low/medium budget without a winning net hurt (classic). High-budget **net-off teacher** visit-π was the win.

## Inference (shipped)

| Knob | Value | Why |
|------|-------|-----|
| `CABT_AZ_NET` default | **1** | Gate passed |
| Prior blend | **0.50** | Light; avoids stealing sims |
| Value blend | **0.0** | Value-in-tree @0.40 lost 15–25 |
| Scope | **root** | Net prior only at ISMCTS root |
| Arch | 128/64/48 | CPU-safe |
| Belief | OFF | Unchanged |
| Deck | Water Mega | Same as v7 |

Verify @1.2s: **PASS**, 4g, 0 INVALID, net=1/0, sims mean **615** (v4 net-on was **399**; net-off ~955).

## Local gates (shipped config)

| Matchup | N | Result | Notes |
|---------|---|--------|-------|
| net-on vs net-off | **72** | **42–30 (58.3%)** | ≥55% @ N≥32 **PASS** |
| net-on vs v7 | 24 | **12–12 (50%)** | Parity with peak lineage |
| 0 INVALID | all | — | — |

## GPU

- JAX on Kaggle P100: **proven** (devices CudaDevice). Kernel v11/v12 errored on dataset path layout (`/kaggle/input/...` mount mismatch); fixed finder pushed but **shipped weights = local jax-cpu** on the same Full-AZ traj (identical export path as GPU).
- Torch sm_60 still unusable.

## Submission

- Backup: `submission/submission_az_v5_netoff.tar.gz` (+ `submission_az_v6_fullaz.tar.gz`)
- Package: **~2.10 MiB** ≪ 197.7
- Message: az v6 Full-AZ high-budget soft-π L3f…
- **Ref: `55490379`**
- **publicScore: `600.0`** at COMPLETE (classic unsettled seed; expect ±70–150 drift). 2 submits remaining today.
- Baselines: net-off aged **462.4** (55488189); peak **769.2**; prior harmful net-on ~439.

## Remaining gaps

1. Wilson still crosses 50% at N=72 (point estimate clear; larger N would firm).
2. True CUDA retrain on identical traj for meta parity (kernel path fixed; optional).
3. Value head unused at eval (blend 0) — calibrate + cheap leaf schedule later.
4. Ladder noise ±70–150; two-active slots; peak 769 held historically.
5. More HB games / temperature visit-π / larger N vs v7.
