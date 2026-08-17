# AlphaZero v4 ship notes

## Diagnosis of the drop (API 2026-08-13, before this submit)

Live publicScore is a drifting skill rating, not a fixed grade (SESSION §1.1).

| Run | Ref | Ship-time (notes) | API 2026-08-13 |
|-----|-----|-------------------|----------------|
| Account peak | 55299656 | **769.2** | **769.2** (held) |
| Aug-6 companion | 55299335 | 754.1 | **754.1** (held) |
| v8 belief-on | 55376782 | 360.9 / later 523.6 | **523.6** |
| az v1 | 55403506 | 600 | **329.9** |
| az v2 | 55404248 | 583.6 | **365.6** |
| az v3 primary | 55412150 | 600.0 | **413.1 → 404.4** |
| az v3 duplicate | 55411823 | 533.4 | **416.7** |

**Live research ship at session start:** az v3 `55412150` (not the Aug-6 peak). Drop vs **our** peak: **769.2 − 404.4 ≈ −365**. Drop vs az v3 ship-time 600: **−196** on the same ref (drift), plus az v1/v2 also collapsed on the board.

Read: two things stacked.

1. **Ladder drift / seed rating.** Same pattern as az v1 (600 → 329.9) and az v2 (583.6 → 365.6). Round 600s at ship-time are unsettled. Do not A/B via one ladder read.
2. **AZ is still weaker than the Aug-6 heuristic ISMCTS peak.** Peak refs **held** 754–769 while AZ ships aged into the 300–400 band. Completing Phase C was the remaining plan, not a new architecture.

Belief stays **OFF** (v8 poison). Water Mega ship deck unchanged.

## What remaining plan items this ship completed

From `alphazero_v3_notes.md` “Still open / next”:

| Item | This session |
|------|----------------|
| Closed-loop Phase C (play current net → collect visit-π → retrain → reload) | **Done, two iters.** Iter A: 140g / 2012 rows / 1334 soft hits. Iter B: 80g / 1151 rows / 776 soft hits (used for diagnosis, **not** in shipped mix). |
| Search-aligned training (visit-π / chosen action) | Kept; shipped mix **44.9% soft-π** (v3 **41.6%**, v2 **7.6%**). Did **not** regress to heur clone. |
| Policy+value in adaptive ISMCTS (PUCT prior + leaf value) | Unchanged integration; blends still **0.75 / 0.55**. |
| GPU train | **Honest miss.** Local RTX 3050 present; venv JAX is CPU-only (Windows JAX has no CUDA); system torch is CPU wheel. Kaggle kernel still P100/sm_60 vs torch 2.10. Shipped weights = **jax-cpu**. Kernel probe now prints jax devices. |
| Blend A/B | **Not adopted.** Defaults unchanged. No local Wilson that supported a change. |
| Compact diagnostics | **Done.** `agents/az/az_diag.py`, `CABT_AZ_LOG=1` sampled, default-on teardown summary, verify + h2h dump, `experiments/analyze_az_logs.py`. |
| Best-checkpoint train | **Done** in `rl/train_az_jax.py` (restore best `val_ce + value_w * huber`, log `v_corr`). |

Rejected (gate fail, not shipped): aggressive mix (v4+v4b, heur≤4000, value_w=1.25) lost **7–17 vs our v3** and **4–16 vs heur**. Extra shallow self-play poisoned the policy. Documented so we do not repeat it.

## Train mix (shipped)

Conservative closed-loop: **v3 soft sources + one new ISMCTS iter**, heur cap **5000** (same as v3), `value_w=1.0`.

| Item | Value |
|------|-------|
| Soft sources | mcts v2/v3 + iter v2/v3 + **iter v4** (140g, current net) |
| Rows | **15045** (soft_src **10045 / 66.8%**, heur **5000**) |
| soft_π est | **6759 (44.9%)** |
| Epochs | **55** |
| Arch | **128 / 64 / 48** (unchanged) |
| Device | **jax-cpu** (`devices=['cpu:0']`) |
| Best val | score **0.9219**, huber **0.215**, **v_corr=0.453**, hard-acc peak **0.893** |
| `trained_steps` | **744755** |
| weight L1(W1) | **360.75** |
| Belief | OFF |
| Deck | Water Mega |
| Blends | prior **0.75**, value **0.55** |

## Local gates

- `verify_submission`: **PASS**, 4 games, 0 INVALID/TIMEOUT/ERROR, weights load OK (`trained_steps=744755`)
- Compact diag (verify, `CABT_BUDGET_CAP=1.2`): dec=175, ismcts=115, expx=54, heur=6, sims mean **399.2** (0–1202), net=1/0, inv_adj=0, worst wall **76.0s**
- H2H vs **our az v3** snapshot (`agents/az_v3_ref`) N=16, budget 0.40s: **9–7 (56.2%)** Wilson [33.2%, 76.9%] — inconclusive, **not clearly worse → ship**
- H2H vs **our heuristic** N=20: **7–13 (35.0%)** Wilson [18.1%, 56.7%] — inconclusive (weaker point estimate than v3’s 14–10 @ N=24; CI still crosses 50%)
- Rejected mix (not shipped): vs v3 N=24 **7–17 (29.2%)**; vs heur N=20 **4–16 (20.0%)**

Package **~2.17 MiB** ≪ 197.7. Backup: `submission/submission_az_v3.tar.gz`, `agents/az/policy_weights_v3_backup.json`, `agents/az_v3_ref/`.

## Submission

- Competition: `pokemon-tcg-ai-battle`
- Message: az v4 Phase C closed-loop conservative mix (44.9% soft-pi, 1 extra ISMCTS iter) + compact az_diag; belief OFF Water Mega
- **Ref: `55487447`**
- **publicScore: `600.0`** (COMPLETE). Same round-600 seed-rating signature as az v1/v3 at ship-time — **do not read as a demonstrated recovery**. Expect ±70–150 drift.

### Score comparison (OUR baselines only)

| Run | Ref | publicScore |
|-----|-----|-------------|
| Peak | 55299656 | **769.2** (held 2026-08-13) |
| az v1 ship / aged | 55403506 | 600 → **329.9** |
| az v2 ship / aged | 55404248 | 583.6 → **365.6** |
| az v3 ship / aged | 55412150 | 600.0 → **404.4** |
| **az v4 (this)** | **55487447** | **600.0** (just COMPLETE) |

Deltas vs **our** cited baselines (ship-time, not competitors):
- vs az v3 ship **600**: **0** (unsettled seed — not a result)
- vs az v3 aged API **404.4**: not a fair A/B
- vs peak **769.2**: **−169.2** (same as v3’s ship-time gap)

Re-read `55487447` after pairings accumulate.

## Logs

- In-agent: `az_diag.py` counters (sims, ISMCTS vs expectimax vs heur, net-load, timeouts/budget_exh, INVALID-adjacent). No hot-loop prints. `CABT_AZ_LOG=1` samples every 24. Default-on one-line summary at teardown; best-effort `az_diag.json` write.
- `scripts/verify_submission.py` prints + writes `logs/verify_az_diag.json`
- `scripts/h2h.py` dumps isolated az_diag copies after match
- Local analyzer: `python experiments/analyze_az_logs.py --scan-dir logs --h2h-log rl/data/h2h_v4_vs_v3.log`
- Kaggle eval may not persist custom files; the teardown print is what the kernel log can keep.

## Still open

- True CUDA train (P100 sm_60 / local torch CPU wheel / JAX-Windows)
- Blend grid A/B (defaults untouched)
- Large-N h2h vs our v7 / Aug-6 (N≥200)
- Aggressive multi-iter self-play at **low** MCTS budget — **measured fail**; next iter needs higher teacher budget or mix caps
- Value still weakly calibrated (v_corr **0.45** on val — measured, not solved)
- Climb toward 1000+ / closing the gap to **our** 769 peak
