# Logging and mistake mining

## What exists today

The local agent already emits useful evidence:

- `experiments/diag_*.jsonl` and the verify diagnostics contain decision counts,
  search/expectimax fallback counts, simulation counts, invalid actions, and
  exception counters.
- `experiments/*.log` / `*.txt` contain local head-to-head and gauntlet results.
- `rl/gen_trajectories.py` records encoded states, legal encoded actions,
  teacher action, teacher visit-policy when ISMCTS exposes it, and terminal
  outcome in compressed `.npz` files.
- Kaggle training notebooks can preserve their stdout and exported weights when
  the notebook output is downloaded. These are training logs, not ladder
  decision logs.

## What Kaggle cannot give us

The ladder evaluator runs remotely on CPU. Custom `az_diag` files usually do
not come back from scoring, so we cannot scrape per-game ladder logs from our
submission or from other competitors' agents. The public score is a noisy
ladder observation, not a replay database. Do not claim that a Kaggle score
contains per-decision mistakes.

What is honest and available:

1. local candidate-vs-teacher or self-play loss mining;
2. local verification of the packaged diagnostic counters;
3. optional Kaggle GPU training stdout/metrics when the notebook artifact is
   explicitly downloaded;
4. compact in-agent counters only when the evaluation path actually returns
   them.

## Local closed loop

Run the candidate against a strong local teacher (net-off, v7, or ISMCTS):

```powershell
python rl/mine_mistakes.py --games 24 --candidate agents/az `
  --teacher agents/az_netoff --out rl/data/mistakes.npz
```

For every singleton decision, the miner stores the 48-d state, padded legal
action features, teacher one-hot policy/action, candidate action, disagreement,
game id, and final candidate outcome. By default it retains every disagreement
plus every decision from games the candidate lost. `--keep-all` is useful for a
balanced diagnostic export.

Mix high-budget soft-π trajectories with mistake rows and use an early-stopped,
weight-decayed small MLP:

```powershell
python rl/train_az.py `
  --data rl/data/traj_combined_full_l4.npz,rl/data/mistakes.npz `
  --epochs 25 --patience 4 --weight-decay 0.0001 `
  --round-digits 6 --out agents/az/policy_weights_candidate.json
```

Training reports validation loss, action accuracy, and the train/validation
gap each epoch. It restores the best validation-loss checkpoint and rounds
exported JSON weights by default; `--round-digits -1` preserves full precision.
The current architecture is only `128/64/48` and inference remains pure Python.

## Gate before shipping

Do not replace the current L4 weights merely because validation improves.
Compare candidate net-on against current L4 and net-off with roughly 600+
simulations, zero invalids/errors, value blend `0.0`, and belief OFF. Require a
paired local improvement or a clear non-regression with adequate sample size.
Only after that gate should there be one Kaggle submission and score poll.
