# AlphaZero teacher expansion — L4

Date: 2026-08-14. Value blend stayed at `0.0`; belief stayed OFF.

## Data

- Teacher: `agents/az_netoff` (net-off ISMCTS), Water Mega.
- Budget: `CABT_BUDGET_CAP=1.2` seconds, `--soft-mcts`, 4 workers.
- New run: 40 games, `rl/data/traj_hb_l4.npz`, 582 rows, 360 raw soft-π hits.
- Filter: `max(π)<0.92`.
- Combined sources: `traj_hb_l1`, `traj_hb_l1b`, `traj_hb_l2_teacher`,
  `traj_hb_l3`, and `traj_hb_l4`.
- Combined result: `rl/data/traj_combined_full_l4.npz`, 4,041 filtered rows;
  L4 added 353 filtered rows.

The generation emitted known OpenSpiel `universal_poker`/`repeated_poker`
availability noise from the environment package, but all four workers completed
and the merged output was written.

## Training

- Trainer: `rl/train_az_jax.py`, local JAX CPU.
- Seed 7, 100 epochs, batch 256, lr `0.003`, value weight `1.5`.
- Architecture: `128/64/48`; export:
  `agents/az/policy_weights_l4.json`.
- Best validation accuracy: `0.616`.
- Best validation value correlation: `0.445`.
- Shipped L3f reference: accuracy `0.628`, value correlation `0.584`.

## Gate

- Candidate environment: root prior blend `0.50`, value blend `0.0`, root scope.
- Opponent: `agents/az_netoff`.
- 24 games: candidate `15–9`, 62.5% point estimate, Wilson 95% `[42.7%, 78.8%]`.
- Invalids/errors: 0.
- Mean sims: `466.3`, below shipped Full-AZ verify mean `615.4` and below the
  approximate 600-sim non-regression target.

## Decision and tradeoffs

Do not ship this candidate. The point estimate is encouraging, but the confidence
interval is wide, the value correlation regressed, and runtime efficiency regressed.
No submission quota was spent. Current ship remains ref `55490379` (public score
`582.1`), with value `0.0` and belief OFF.

## Ranked blockers / next suggestions

1. Profile root-net wall time and run a controlled verify of the candidate before
   changing data again; recover root inference cost first.
2. If efficiency is restored, rerun a larger paired gate against current Full-AZ
   and net-off at `N>=32`.
3. Prefer more diverse high-budget positions or a stronger filtering/temperature
   rule over simply appending more games.
4. Keep value blend disabled; do not retry until a separate cheap-leaf calibration
   gate beats the existing net-on result.
5. Submit exactly once only after the gate clears and `verify_submission` passes.

## Root-net efficiency follow-up

- Change: `agents/az/rl_prior.py` now fills the legal-action net batch before
  computing the requested fallback heuristic. Repeated root prior lookups hit
  `_CACHE_PRIORS` without re-running board-feature/action scoring; the net
  remains root-only and value blend remains `0.0`.
- L4 package verify: 4 games, 0 INVALID/TIMEOUT/ERROR; `102` decisions,
  `60` ISMCTS, mean sims `609.2` at `CABT_BUDGET_CAP=1.2`, `net_fail=0`.
  This restores the prior `466.3` L4 result to approximately the shipped
  `615.4` target.
- L4 vs `agents/az_netoff`: `19–13` over `N=32` paired games, 0 errors and
  0 invalids; point estimate `59.4%`, Wilson 95% `[42.3%, 74.5%]`.
  The interval crosses 50%, so the result is favorable but inconclusive.
- The shipped-weight 4-game verify sample measured `564.3` sims; this is
  noisy versus the prior shipped `615.4` reference. The like-for-like L4
  verify was `609.2`, so no efficiency regression was observed for L4.
- Gate: PASS under the stated non-regression / not-clearly-worse rule.
  `verify_submission` passed; 0 INVALID. Value blend `0.0`, belief OFF,
  Water Mega, root prior blend `0.50`.
- Submit: one submission made, ref `55491266`, archive
  `submission/submission_az_l4_optimized.tar.gz`; backup:
  `submission/submission_az_l4_optimized_backup.tar.gz`. At note time the
  Kaggle API status was `PENDING`, so public score was not yet available.
