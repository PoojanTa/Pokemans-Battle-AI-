# AlphaZero analysis cockpit notes

Date: 2026-08-14. Competition: `pokemon-tcg-ai-battle`. Evidence is from the shipped
Full-AZ context, local gates, exported weights, and verify diagnostics. Unknown values
are intentionally not estimated.

## Current path and alternatives

- **Current ship:** ref `55490379`, seed `600.0`, `CABT_AZ_NET=1`, root prior blend
  `0.50`, value blend `0.0`, scope `root`, belief OFF, Water Mega.
- **Local evidence:** Full-AZ net-on vs net-off `42–30` (`58.3%`, `N=72`); vs v7
  `12–12`. Verify: PASS, 0 INVALID, mean sims `615` at the `1.2s` cap.
- **Baseline:** v5 net-off; mean sims `955` at the same cap. Its aged public score
  was `462.4`.
- **Historical reference:** peak public score `769.2`; it is held off-slot and its
  complete configuration is not available in the current evidence.
- **Public score:** current Full-AZ seed `600.0`; ladder drift is expected and is not
  treated as a clean architecture measurement.

## Hyperparameters / quality

| Item | Evidence |
|---|---|
| CABT_AZ_NET | `1` |
| Prior / value blend | `0.50 / 0.0` |
| Prior scope | `root` |
| PUCT c | **unknown** |
| Branch / min sims | `8 / 120` |
| Budget / overage | `1.2s / overage unknown` |
| Belief / deck | `OFF / Water Mega` |
| Encoding | `48` state dims, `24` action dims |
| Net architecture | `128 / 64 / 48` |
| Training data | `3,688` filtered rows, soft-π source `65.3%` |
| Validation | best action accuracy `0.628`, `v_corr=0.584` |
| Export | `trained_steps=298,800` |
| Runtime | 0 INVALID; net-on mean sims `615`; net-off `955` |

Layer quality: encoding dimensions and runtime counters are measured; policy quality
has a validation accuracy and a passing local gate; the value head has measured
validation correlation but is unused at evaluation; ladder transfer is noisy.

## Ranked beast-mode blockers

1. **Ladder transfer (High):** current public `600.0` is a fresh seed versus the
   historical `769.2`; two active slots and rating drift prevent clean attribution.
2. **Value head (High):** `v_corr=0.584` is not enough to enable it; the prior
   value-in-tree test lost `15–25`. We need a cheap-leaf/calibration gate.
3. **Teacher coverage (Medium):** only `3,688` filtered rows and `65.3%` soft-π
   source are shipped; larger high-budget coverage is not measured.
4. **Compute efficiency (Medium):** root net cost leaves `615` sims versus `955`
   for net-off at the same cap.
5. **Belief / peer breadth (Unknown):** belief remains OFF after a poison result;
   stronger peer and complete multi-iteration self-play evidence is incomplete.

## Phase-B result and current public state

- Tested the highest-ranked safe lever: value blend `0.10` with the existing root
  Full-AZ policy. The local run was stopped after 7/24 games at `2–5` (value variant
  wins), so it failed the direction-of-travel gate and was reverted.
- No second submission was made. This preserves quota and avoids shipping a known
  locally losing value change.
- API re-read: ref `55490379` is COMPLETE at public score `582.1`; net-off ref
  `55488189` is `448.4`; historical peak remains `769.2`.
- Verify diagnostics remain clean: `74` decisions, `51` ISMCTS, `22` expectimax,
  `1` heuristic fallback, mean sims `615.4`, `net_ok=1`, `net_fail=0`,
  `invalid_adj=0`, `exceptions=0`.

## Next plan

1. Keep value blend at `0.0`; the conservative probe failed directionally.
2. The next experiment should target teacher coverage (more high-budget soft-π rows)
   or root-net compute cost, with a local gate before any submit.
3. Preserve the current Full-AZ ref and remaining quota until one of those levers
   beats the local baselines. Submit once only after PASS, then collect score plus
   `az_diag` and verify/analyze logs.

## Teacher expansion result

- Generated `traj_hb_l4.npz`: 40 additional net-off ISMCTS teacher games at
  `CABT_BUDGET_CAP=1.2`, 582 decision rows, 360 raw soft-π rows.
- Combined L1/L1b/L2-teacher/L3/L4 and applied the existing soft target filter
  `max(π)<0.92`: `traj_combined_full_l4.npz`, 4,041 filtered rows. The new L4
  contribution is 353 filtered rows.
- Retrained `agents/az/policy_weights_l4.json` with JAX CPU, seed 7, 100 epochs,
  batch 256, lr `0.003`, value loss weight `1.5`, architecture `128/64/48`.
  Best validation accuracy was `0.616`; value correlation was `0.445`, below
  shipped L3f `0.584`.
- Local gate against `agents/az_netoff`, 24 games, root prior `0.50`, value `0.0`:
  candidate `15–9` (`62.5%` point estimate, Wilson `[42.7%, 78.8%]`), zero
  invalids/errors. Diagnostics measured mean sims `466.3`, below the shipped
  Full-AZ verify mean `615.4`; this is not an efficiency non-regression.
- No package replacement or Kaggle submission was made. Current ship remains
  ref `55490379` / `582.1`; value remains `0.0`, belief remains OFF.

## Updated ranked blockers

1. Ladder transfer/noise remains high and is not actionable without a gated tar.
2. Root-net compute remains medium-high: candidate coverage improved the point
   win rate but did not preserve the ~600-sim runtime target.
3. Teacher quality is still unresolved: +353 filtered rows did not improve
   validation correlation; more rows alone are not sufficient.
4. Value head remains gated off after the failed `0.10` probe.
5. Larger paired N against Full-AZ/net-off is needed before treating `15–9` as
   a durable improvement.

## Root-net efficiency follow-up

- `agents/az/rl_prior.py`: root policy calls now populate the legal-action
  batch before computing fallback heuristics, so repeated root lookups use the
  cached priors without repeating board/action scoring. Scope stays `root`;
  value blend stays `0.0`.
- L4 verify after the change: `609.2` mean sims over `102` decisions
  (`60` ISMCTS), `net_fail=0`, `0` invalids/timeouts/errors. Previous L4:
  `466.3`; shipped reference: `615.4`.
- L4 vs net-off, paired `N=32`: `19–13` (`59.4%`), Wilson 95%
  `[42.3%, 74.5%]`, zero errors/invalids. Favorable point estimate but
  inconclusive confidence interval; accepted as not clearly worse.
- Gate result: PASS. One submit only: ref `55491266`, archive
  `submission/submission_az_l4_optimized.tar.gz`; backup tar saved alongside
  it. API status: `COMPLETE`, publicScore `600.0`.
- Active peer ref `55490379` re-read at publicScore `451.3` (ladder drift).
  Do not treat the gap as a clean architecture comparison.

### Updated ranked blockers

1. Kaggle score/ladder transfer: ref `55491266` COMPLETE at public `600.0`;
   peer active `55490379` at `451.3`. Ladder remains noisy.
2. Statistical confidence: `19–13` favors L4 but its Wilson interval crosses
   50%; larger paired evidence is still needed before another training change.
3. Root-net efficiency: fixed for L4 at `609.2` sims, close to shipped `615.4`;
   repeat a same-weight multi-game verify only if ladder read-through stays weak.
4. Teacher quality: L4 validation `v_corr=0.445` remains below L3f `0.584`;
   no more rows or value blend until score/gate evidence justifies it.
5. Value/belief: value remains `0.0`; belief remains OFF.

## Probability-path decision

- Audit: `experiments/probability_pipeline_plan.md`.
- Fork: `agents/prob`, preserving adaptive ISMCTS and expectimax while
  replacing the RL prior with a cached temperature-0.80 softmax over visible,
  observation-driven heuristic scores. Network-free, belief OFF.
- Compute: N=48 mean **993.5** sims at `CABT_BUDGET_CAP=1.2` (near the net-off
  ~955 anchor; vs v7 N=24 mean 910.8). Runtime is not the blocker.
- **Larger gate (held, no submit).** Quota: 0 submits today, 5 remaining; none
  spent. Current ship refs `55491266` / `55490379` unchanged.
  - T=0.80 vs net-off **N=48: 23–25 (47.9%)**, Wilson `[34.5%, 61.7%]`, 0 INVALID.
  - T=0.80 vs v7 **N=24: 11–13 (45.8%)**, Wilson `[27.9%, 64.9%]`, 0 INVALID.
  - T=0.70 vs net-off **N=24: 11–13 (45.8%)**, Wilson `[27.9%, 64.9%]`, 0 INVALID.
  - Earlier N=24 vs net-off 14–10 (58.3%) did not replicate. Neither ≥55% vs
    net-off with confidence nor a v7 tie-while-faster. **No tar, no submit.**

Next suggestion: treat `55491266` / `600.0` as the new L4-optimized public
seed; compare against contemporaneous ladder state before any further submit
or retraining. Probability fork stays local.

## How to open the cockpit

In Cursor press **Ctrl+Shift+P** → **View: Open Canvas** → open
`az-ismcts-pipeline-dashboard.canvas.tsx`. The optional browser companion is
`experiments/pipeline_3d_preview.html`.

## Logging and RL loop status

- **RL ship status: ON.** `agents/az/net.py` uses `CABT_AZ_NET` default
  `"1"`; current ship ref is **55491266**. The net is used for root policy
  priors only. `CABT_AZ_VALUE_BLEND` remains `0.0`; belief remains OFF.
- **Kaggle log reality:** remote CPU ladder scoring normally does not return
  custom `az_diag` files. We cannot recover per-game ladder decisions or
  scrape other competitors' logs. Available evidence is local diagnostics,
  local H2H/self-play logs, downloaded training stdout when present, and the
  public score (which is ladder-noisy).
- **Local mining:** `rl/mine_mistakes.py` runs candidate net-on versus a
  strong local teacher and writes `rl/data/mistakes.npz`. It stores encoded
  states, legal action features, teacher action/π, candidate action,
  disagreement, game id, and final outcome. Default retention is
  disagreements plus all rows from candidate losses.
- **Anti-overfit training:** `rl/train_az.py` now supports mixed `.npz` inputs,
  AdamW weight decay, validation-loss early stopping, best-checkpoint restore,
  train/validation gap reporting, and rounded compact JSON export. Keep the
  `128/64/48` MLP unless a measured gate justifies a smaller model.
- **Current mining/training artifact:** completed locally on 2026-08-14. The
  candidate net-on agent was played against `agents/az_netoff` for `24` games
  at `CABT_BUDGET_CAP=0.8`: `9` wins / `15` losses, `248` retained rows from
  `280` singleton decisions, including `82` disagreements. The miner completed
  with no game errors and wrote `rl/data/mistakes_l4_vs_netoff.npz`.
- **Mixed training:** combined the `4,041`-row high-budget soft-π dataset with
  the `248` mistake rows (`4,289` total). CPU PyTorch training used the
  `128/64/48` MLP, AdamW weight decay `1e-4`, `25` epochs, and patience `4`.
  Best validation accuracy was `0.636`; restored best validation loss was
  `1.7427` (`val_ce=1.5462`, `val_huber=0.1965`), with final train/validation
  total-loss gap `-0.0316`. Compact weights were exported to
  `agents/az/policy_weights_mistake_candidate.json` (`trained_steps=96,525`).
- **Candidate package verification:** PASS, `4` games, `0` INVALID/TIMEOUT/
  ERROR; mean `921.3` sims over `115` decisions. The diagnostic path reported
  `net=1/0`, `inv_adj=0`, and `exceptions=0`.
- **Local gate:** ran paired `N=32` gates at `CABT_BUDGET_CAP=1.2`, value
  `0.0`, belief OFF, root prior `0.50`, with mean candidate search `967.1`
  sims versus net-off and `966.3` versus L4. Candidate vs L4 was `19–13`
  (`59.4%`, zero errors/invalids), but candidate vs net-off was `13–19`
  (`40.6%`, zero errors/invalids). The net-off regression fails the
  non-regression gate; no package replacement and no Kaggle submission were
  made. The candidate package is retained as
  `submission/mistake_candidate.tar.gz` for audit only.

### Ranked gaps after logging review

1. **Teacher-quality gap (high):** current soft-π validation correlation is
   below the earlier L3f result; mistake rows need measured loss localization.
2. **Ladder transfer/noise (high):** public score cannot identify which
   decisions failed.
3. **Runtime (medium):** root net is near the ~600-sim target but remains a
   CPU budget tradeoff.
4. **Value head (gated):** validation correlation alone is insufficient;
   value blend stays `0.0`.
5. **Belief (gated):** remains OFF after prior regression evidence.

## 2026-08-15/16 two-attempt recovery

- Exact archived v7 restored as ref `55533428` after verification PASS
  (4 games, zero invalid/timeout/error). It seeded at 600.0 and moved to
  **510.6**, so the Aug-6 769.2 rating was not reproduced.
- Broad recovery panel: 88 games, zero invalid/error. V7 beat observation
  11-5, net-off 10-6, and observation 6-2 at the 2.5-second probe; observation
  also lost 2-6 to the Great Tusk-family deck. L4 beat v7 10-6 locally but its
  settled public score remains 413.9.
- Concurrent undescribed refs `55533362` and `55533613` appeared at **630.2**
  and **759.4**. Kaggle reports three submissions today, exceeding the user's
  requested maximum through uncoordinated concurrent submitters. No further
  submit is authorized.
- Full evidence and artifact hashes:
  `experiments/two_attempt_800_recovery.md`.
