# Gap analysis v5 — why ~450 instead of ~800

Date: 2026-08-13. Evidence-only. Unknown stays unknown.

## What the user saw

Kaggle API (session start):

| Ref | Agent | publicScore | Role |
|-----|--------|-------------|------|
| **55487447** | az v4 (net-on Phase C) | **502.9 → 497.6 → 524.8 → 505.7** | Active research ship; notes said 600 at COMPLETE |
| **55412150** | az v3 | **401.4** | Second active |
| 55299656 | Aug-6 peak (v7 lineage) | **769.2 held** | **Not in the 2-active slots** |
| 55299335 | Aug-6 companion | **754.1 held** | Not active |

The ~450 the user sees is the **two-active AZ pair** (502.9 and 401.4 average **~452**), not the 769 peak. Peak refs held; they were displaced by AZ ships. Round-600 at COMPLETE is the known unsettled-seed signature (v1/v3/v4/v5 all did this).

Quota at v5 submit: 3 remaining today (5 daily, 2 used). 2 actives.

## Ranked causes of the ~450 (not “rating noise only”)

### 1. Harmful RL net (architecture + incomplete training) — **primary, measured**

Same ISMCTS, same deck, net on vs off:

| Matchup | N | Result | Wilson 95% | Verdict |
|---------|---|--------|------------|---------|
| **az net-on vs az net-off** | 32 | **10–22 (31.2%)** | [18.0%, 48.6%] | **net-off clearly stronger** |
| az net-on vs v7 | 32 | **10–22 (31.2%)** | [18.0%, 48.6%] | v7 clearly stronger |
| az net-on vs heuristic | 24 | 10–14 (41.7%) | [24.5%, 61.2%] | inconclusive; point estimate worse |
| **az net-off vs v7** | 24 | **12–12 (50.0%)** | [31.4%, 68.6%] | **parity with peak lineage** |
| az net-on vs net-off @ cap 2.5s | 12 | 5–7 (41.7%) | [19.3%, 68.0%] | fuller-budget probe; still leans net-off |
| az v4 shipped vs heur (prior notes) | 20 | 7–13 (35.0%) | — | same direction |

0 INVALID in all isolating A/Bs (`CABT_BUDGET_CAP=1.2`).

The net hurts in **two** stacked ways:

1. **Policy/value quality.** 75% prior / 55% value blend of a weakly calibrated net (`v_corr=0.453`) trained on shallow-teacher + heuristic-clone mix. Aggressive extra self-play already failed locally (7–17 vs our v3) and was not shipped; the conservative mix still lost to net-off.
2. **Compute steal.** Verify net-on @1.2s: sims mean **399**. Verify net-off @1.2s: sims mean **955** (~2.4×). Pure-Python 128/64/48 forwards at every expansion starve the tree.

This is **not** ladder noise. Same-search A/B isolates the net. AZ is systematically weaker than our Aug-6 heuristic ISMCTS peak.

### 2. Two-active slot displacement — **ladder mechanics, not play strength**

Peak 769.2 / 754.1 **held** on the board while AZ occupied the 2 actives (401–505). Displayed score followed the AZ pair. Recovering ~800 first requires a v7-quality agent **in the active slots**, then real AZ gains on top.

### 3. Incomplete AlphaZero (data/Phase C) — **real, secondary to (1)**

Honest label: Phase B imitation + thin Phase C. Not visit-π from **strong** search at full budget.

- Teacher MCTS budgets were 0.15–0.18s (shallow). Mean 399 sims at local cap is not AlphaZero-scale.
- Mix still ~33% heuristic one-hot clone. Soft-π 44.9% is search-aligned in name, not in strength.
- Tiny MLP on 48-d encode cannot represent TCG if the teacher is weak; extra GPU epochs on the **same** traj will not fix (1).

### 4. Search depth at eval — **partial, not the main 450 gap**

v4 verify @1.2s: ISMCTS 115/175 (66%), expectimax 54/175 (31%), heur 6, root guard 0, min sims 120. At full overage (~7s early decisions) fallback rate should drop (unknown / not measured on ladder). Net-off already doubles sims at the same cap, so the search-shallow story is largely **net compute**, not missing ISMCTS code.

### 5. Deck — **not this round’s gap**

`agents/az/deck.csv` == `agents/v7/deck.csv` (Water Mega, fc identical). Same deck + weaker policy ⇒ policy is the gap. SESSION §11 still: empty-bench / early prize-race is a known loss mode and a local deck optimum.

### 6. Belief — **not this gap** (correctly OFF)

v8 belief-on is the poison case study. Left OFF.

### 7. INVALID / timeouts — **not this gap**

Verify net-off: 4 games, 0 INVALID/TIMEOUT/ERROR, worst wall 32s @ cap 1.2. H2H 0 INVALID.

### 8. Ladder noise — **real but not an excuse**

Same-tar drift 600→330 (v1), 584→366 (v2), 600→401 (v3), 600→505 (v4) is documented. Peak **held** 769. Noise does not explain net-on losing 10–22 to net-off.

## Architecture vs incomplete vs noise (honest)

| Layer | Verdict |
|-------|---------|
| World model / ISMCTS | Keep. v7-quality when net is off. Do not rewrite. |
| Tiny MLP 48-d + 75/55 blend | **Architecture choice that currently hurts** at eval (cost + weak calibration). |
| Training | **Incomplete AlphaZero**: imitation of weak/shallow teacher, not full-budget self-play visit-π. |
| GPU | Was incomplete (torch sm_60). **Now fixed via JAX GPU** (see below). Retrain on *better data*, not the old traj. |
| Ladder | Noise ±70–150; two-active slots hid the 769 peak. |

## GPU

| Attempt | Result |
|---------|--------|
| Torch 2.10+cu128 on P100 | FAIL sm_60 (no kernel image) |
| pip `torch==2.1.2+cu118` | FAIL: index has 2.2.0+cu118 … 2.7.1+cu118 only; Python 3.12 |
| **JAX 0.7.2 on Kaggle P100** | **SUCCESS** — `CudaDevice(id=0)`, backend gpu, 55 ep / 13033 rows in ~61s, `device=jax-gpu`, best_acc 0.880 |

Kernel v10: https://www.kaggle.com/code/poojankumartandel/pokemon-tcg-alphazero-train  
Those weights are still v3-combined imitation — **do not ship**. GPU is unblocked for a high-budget teacher retrain.

Local Windows JAX remains CPU-only; inference stays pure-Python CPU.

## What changed this session

1. Isolating A/Bs (above).
2. **Shipped net-OFF** `agents/az_netoff` (heuristic-prior ISMCTS, no `policy_weights.json`, belief OFF, Water Mega). Local gate: net-on 10–22. Verify PASS, sims 955 vs 399.
3. `agents/az/net.py`: `CABT_AZ_NET` default **0** so repo matches the ship; `CABT_AZ_NET=1` still loads weights for train/ablation.
4. Kaggle kernel trains with **JAX GPU** when backend is gpu; skips torch.

## Submits

| Ref | Hypothesis | publicScore | Notes |
|-----|------------|-------------|-------|
| **55488189** | Net-off / v7-quality search | **600.0 → 432.0** | Same seed-then-drift as v1/v3/v4. Local net-off **tied v7 12–12** so this is not a “wrong agent” signal yet. Backup: `submission/submission_az_v5_netoff.tar.gz` |
| 55487447 | az v4 net-on (previous) | 505.7 aged | Harmful-net baseline |

3 submits remaining today after this one. **No second submit this session:** az_netoff tied v7 12–12 (not a v7-tar hypothesis), JAX GPU weights are the same harmful traj, and fuller-budget N=12 still leans net-off (5–7). Next submit only after high-budget teacher net beats net-off locally, or 55488189 finishes aging far below v7-like band with a *new* gated fix.

## Remaining path to ~800

1. Let 55488189 age. Local net-off **tied v7 12–12**; expected band is v7-like (754–769) if the ladder agrees, not 1000+. It already read 600 → 432 (same seed-drift as v1/v3/v4) — re-read tomorrow, do not panic-submit v7 (a new v7 tar also starts at ~600, it does not restore ref 55299656).
2. Proper RL: high-budget ISMCTS teacher (`az_netoff` / v7, `CABT_BUDGET_CAP` ≥ 1.0) → **JAX GPU** train → **local A/B vs net-off** before any ladder burn. Light prior only if it wins **and** forwards stay cheap (root-only or skip).
3. Belief stays OFF. No world-model rewrite. 48-d MLP is honest capacity limit until teacher search is strong.
