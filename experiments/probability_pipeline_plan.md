# Probability pipeline plan

Date: 2026-08-14. Scope: CPU-constrained Pokémon TCG battle agent, retaining
the adaptive ISMCTS world model and avoiding large learned models.

## Evidence and ranking

The measured 1.2-second anchors are net-off ≈955 simulations, optimized
root-net ≈609–615, and old net-on ≈399. Full-AZ net-on beat net-off 42–30
locally over 72 games, but the interval was wide and the later trained
mistake candidate lost 13–19 (40.6%) to net-off. The root-net L4 gate was
19–13 over 32 and inconclusive. These results justify preserving search and
testing cheap probability transforms, not assuming a learned policy is
better.

| Rank | Technique | Fit / estimated cost | Accuracy expectation | Decision |
|---|---|---|---|---|
| 1 | Softmax/Boltzmann over observation-driven heuristic scores | Excellent; one pass over legal actions, effectively negligible versus search | Small directional gain from calibrated exploration; unknown until paired gate; should match net-off compute | **Add first** with temperature 0.7–1.0 |
| 2 | Observation prior for hidden information | Good if based only on visible board, deck counts, discard, prizes, and legal options; negligible cost | May improve stochastic attack/card choices; no positive score claim without gate | **Add as bounded bonus**; no templates |
| 3 | Thompson/UCB/PUCT exploration | Already present in ISMCTS; CPU cost is negligible | Search already gets this benefit; tune only with paired evidence | **Keep**, do not rewrite |
| 4 | Monte Carlo outcome estimation | Good for uncertain attacks, but each engine step costs search time | Potentially useful near lethal/risk decisions; current engine probe already samples selectively | **Keep light probe only**, gate any extra samples |
| 5 | Expectimax stochastic branches | Strong conceptual fit and existing fallback; determinization cost is material | Existing fallback is a known safety path, but not proven better than ISMCTS | **Keep fallback**, do not make deeper by default |
| 6 | Root multi-armed bandit selection | Duplicates root visit-count selection in ISMCTS | No separate expected gain; may destabilize small samples | **Do not add** |
| 7 | Tiny linear/logistic action model | Feasible, but requires clean labels and can overfit the deck | No measured advantage over current heuristic; training adds maintenance | **Defer** until probability baseline gates |
| 8 | CVaR / risk-sensitive prize-race probability | The game has meaningful prize/deck-out risk, but calibration data is absent | Could help avoid high-variance attacks; wrong calibration is dangerous | **Do not add yet**; use existing conservative lethal quantile |
| 9 | Thompson sampling over hidden-world hypotheses | Templates previously poisoned belief; observation-only posterior is safer | Unknown and likely dominated by current determinization | **Do not add** beyond bounded observation features |

## Pipeline formula

For legal actions \(a_i\), first compute the existing observation-driven
heuristic score \(h_i\). The probability prior is

```text
p_i = exp((log(max(h_i, ε)) + b_i) / T) / Σ_j exp((log(max(h_j, ε)) + b_j) / T)
```

`T` is the temperature (default 0.8). `b_i` is a small visible-state bonus
only for action classes already understood by the heuristic; it is bounded so
it cannot override a lethal action. The result is used as a PUCT prior and
does not call a neural network.

At the current 1.2-second cap, estimated time is unchanged (≈1.2s plus normal
engine overhead) and simulations should remain near the measured net-off
anchor (≈955). This is an estimate, not a score prediction. For an optional
light Monte Carlo probe, budget impact is approximately 0.02–0.10s per
decision depending on the number of sampled engine steps; it must be gated
against net-off.

## Add versus avoid

Add the softmax prior and bounded visible-observation adjustment in a separate
`agents/prob/` fork. Keep adaptive ISMCTS, PUCT, conservative lethal quantiles,
light engine-truth attack probing, and expectimax fallback. Default
`CABT_AZ_NET=0`; the old RL module remains optional for ablation only.

Do not add belief templates, value blending, all-node neural inference, a
19k-parameter policy, deeper expectimax, root bandit duplication, or CVaR
calibration without new paired data. No local result should be converted into
Elo or a Kaggle score forecast. A submission is justified only after
verify PASS with zero invalids and a paired N≥24–32 gate against net-off,
the current L4, and v7.

## First implementation gate

`agents/prob` passed `scripts/verify_submission.py` on 1 full game with
0 INVALID/TIMEOUT/ERROR and 0 search exceptions after fixing an option-type
classification bug. At `CABT_BUDGET_CAP=1.2`, paired H2H against
`agents/az_netoff` completed 24/24 with 0 errors and 0 invalids:
probability won 14, net-off won 10 (58.3%, Wilson 95% 38.8–75.5%).
Mean probability search was 777.8 sims. The interval crosses 50%, so this is
promising but inconclusive; no submit was made and the existing Kaggle ship
was preserved.

## Larger paired gate (2026-08-14 close)

All seats swapped, `CABT_BUDGET_CAP=1.2`, default T=0.80 unless noted. Daily
Kaggle quota had 5 remaining (0 submits today); none spent.

| Gate | N | Result | Win rate | Wilson 95% | INVALID | Mean sims | Verdict |
|---|---|---|---|---|---|---|---|
| T=0.80 vs `agents/az_netoff` | 24 | 14–10 | 58.3% | 38.8–75.5% | 0 | 777.8 | inconclusive |
| T=0.80 vs `agents/az_netoff` | 48 | 23–25 | 47.9% | 34.5–61.7% | 0 | 993.5 | inconclusive; N=24 did not hold |
| T=0.80 vs `agents/v7` | 24 | 11–13 | 45.8% | 27.9–64.9% | 0 | 910.8 | inconclusive; not a faster-sim tie-win |
| T=0.70 vs `agents/az_netoff` | 24 | 11–13 | 45.8% | 27.9–64.9% | 0 | 967.8 | inconclusive; no further grid |

Submit rule was: clearly beat net-off (≥55% with reasonable confidence) **or**
tie v7 while faster. Neither held. Quota preserved. Current Kaggle ship remains
ref `55491266` / `55490379` (L4 / Full-AZ); `agents/prob` stays a local fork.
