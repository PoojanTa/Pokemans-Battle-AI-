# Pipeline Architect estimation notes

This document explains the live estimates in
`C:\Users\POOJAN\.cursor\projects\c-Users-POOJAN-E-Project-Kaggle-The-Pok-mon-Company-pokemon-tcg-ai-battle\canvases\pipeline-architect.canvas.tsx`.
It is a research model, not a competition score predictor. Unknowns remain unknown.

## Measured anchors

- At `CABT_BUDGET_CAP=1.2`, net-off averaged about **955 ISMCTS simulations**.
- The optimized Full-AZ root-net path averaged about **609–615 simulations**.
- The older net-on path averaged about **399 simulations**.
- Current Full-AZ evidence: local net-on vs net-off **42–30 (58.3%, N=72)**.
- Optimized L4 evidence: **19–13 (59.4%, N=32)**, with a Wilson interval crossing 50%.
- Value correlation was once `0.584`, but value-in-tree testing lost `15–25`; value blend remains gated at `0`.
- Belief-on is treated as a large regression risk after the v8 poison result.
- Public ladder transfer is noisy (roughly ±70–150 in the notes), so the UI does not output ladder Elo or a public-score prediction.

## Estimate formulas

### Simulation estimate

The UI starts from the measured anchor:

```text
base_sims = 955 if net is OFF
            615 if net is ON with the ~19k parameter model
            390 if net is ON with the larger hypothetical model

sims = max(min_sims,
           base_sims
           × (0.62 if net scope is all-nodes else 1)
           × max(0.65, 1 - 0.025 × (branch_factor - 8))
           × (max(0.65, 1 - 0.025 × rollout_plies) if rollouts ON else 1)
           × budget_seconds / 1.2)
```

The `390` hypothetical value is intentionally a conservative approximation of the
old net-on anchor, not a new measurement. The larger model warning is about CPU
evaluation cost and simulation collapse; its accuracy is marked uncertain/down.

### Time estimate

```text
time = max(0.4,
           budget_seconds
           + 0.55 if belief ON
           + 0.035 × rollout_plies if rollouts ON
           + 0.45 if larger net selected)
```

This is an overage-risk indicator under a two-vCPU-style mental model, not a
benchmark. The actual competition runner can have different scheduling and
overage behavior.

### Relative strength score

The displayed `relative strength / 100` is a directional score, anchored to
net-off at 100. It adds a small diminishing-returns term from simulations and a
small light-prior benefit, then applies qualitative penalties:

- Value enabled: down unless the blend is very small; current evidence does not
  justify a positive claim.
- Belief enabled: large downweight.
- Rollouts: small downweight because they consume budget without measured quality.
- Larger net: small downweight because CPU cost rises and accuracy is unknown.

This is deliberately not Elo, a win probability, or a publicScore forecast.

## Interpretation

Use the canvas to compare directions and expose tradeoffs. A configuration that
looks strong in the model still needs a local paired gate, zero-invalid verify,
and a package review before anyone considers a competition change. The canvas
does not edit `agents/az`, create a tar, or submit to Kaggle.

## Probability path update

The recommended *research* replacement remains `agents/prob`: the same adaptive
ISMCTS, determinization, conservative lethal quantile, and expectimax fallback,
with a network-free Boltzmann prior over visible heuristic scores. Default
temperature is `0.80`; the prior is cached once per legal select and adds no
engine steps. The bounded observation bonus uses only visible board facts
(opponent HP and energy need), never belief templates.

**Architect preset:** Probability path = net OFF, softmax ON, value 0, belief
OFF, expectimax ON, rollouts OFF, budget 1.2s. Use `base_sims ≈ 955–994` at the
1.2s cap (measured N=48 mean **993.5**). Time is approximately 1.2s plus normal
overhead. This is a compute estimate, not an accuracy or ladder prediction.

**Gate close (held, no submit):** T=0.80 vs net-off N=48 was **23–25 (47.9%)**,
Wilson 34.5–61.7%, 0 INVALID. vs v7 N=24 was **11–13 (45.8%)**. One-point
re-gate T=0.70 vs net-off N=24 was **11–13**. Early N=24 14–10 did not hold.
Keep the canvas preset on this path for comparison, but do not package or
submit until a later paired gate actually clears.

## Literature ablation: progressive widening (rejected)

The literature map in `experiments/literature_methods_map.md` records the
fit assessment for ISMCTS, determinization, particle beliefs, PUCT, progressive
widening, RAVE/AMAF, risk-aware reward, lightweight evaluators, and CFR. The
first new-method test added a bounded square-root progressive-widening frontier
to non-root `agents/prob` nodes, guarded by `CABT_PROGRESSIVE_WIDENING=1`.
Root attacks remained reachable and belief templates stayed off.

At `CABT_BUDGET_CAP=1.2`, paired against `agents/az_netoff`, the ablation was
**9-15 over N=24 (37.5%)**, with 0 errors/invalids and mean 878.2 simulations.
It is rejected and remains disabled. No package or Kaggle submission was made;
the existing live references are unchanged. The negative result suggests that
the current heuristic candidate filter is already a useful progressive-unpruning
mechanism, while delaying non-root actions starves tactical card sequences.

## Literature ablation: bounded observation model

The next bounded determinization test is implemented in `agents/az/belief.py`
enabled by default and disabled with `CABT_OBS_MODEL=0`. It uses only public opponent evidence already
available to the engine: visible hand/board/discard/prizes, energy, and
stage/pre-evolution cards. Its likelihood is card-local and copy-bounded; it
does not infer a 60-card archetype from one id. Templates remain off and the
ablation forces the AZ learned prior/value scope off so the comparison remains
network-free.

At the 1.2-second cap, N=32 head-to-head against `agents/az_netoff` was
**18-14 (56.2%)**, 0 errors/invalids, Wilson 95% `[39.3%, 71.8%]`.
This passes the requested 55% point gate but remains statistically
inconclusive. Package verification is required before any single submission;
the model should be described as a bounded candidate, not a proven general
opponent posterior.
