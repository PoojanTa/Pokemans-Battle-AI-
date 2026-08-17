# Literature-to-method map for the Water Mega agent

Date: 2026-08-14. This map starts from the actual cabt setting: a fixed
Water Mega deck, hidden opponent deck/hand, stochastic draws/coins, legal
atomic selections, CPU-only evaluation, a roughly 1.2 second local cap, and
about 197.7 MiB of submission space. The local reference is the adaptive
determinized ISMCTS agent (`agents/az_netoff` / v7 family), not AlphaZero for
perfect-information chess or Go.

## Sources and applicability

| Method | Paper/source | Fit here? | Estimated cost / accuracy | Test decision |
|---|---|---|---|---|
| Information Set MCTS (SO-ISMCTS) | Cowling, Powley & Whitehouse, *Information Set Monte Carlo Tree Search* (2012), [doi:10.1109/TCIAIG.2012.2200894](https://doi.org/10.1109/TCIAIG.2012.2200894) | **Already fits.** Shared information-set statistics reduce strategy fusion versus a separate perfect-information tree. Our engine API still requires sampled hidden worlds, so this is an approximation rather than a full hidden-state tree. | Existing measured path is about 955 simulations at `CABT_BUDGET_CAP=1.2`; no extra model memory. It is the strongest local baseline. | Keep as the primary search; all changes must beat or tie it. |
| Determinization / PIMC | Cowling, Ward & Powley, *Ensemble Determinization in MCTS for Magic: The Gathering* (2012), DOI [10.1109/TCIAIG.2012.2204883](https://doi.org/10.1109/TCIAIG.2012.2204883); Santos et al., *Monte Carlo tree search experiments in Hearthstone* (2017) | **Fits with care.** Sampling hidden decks/hands is unavoidable in cabt. Fixed archetype templates are unsafe because our opponent is not guaranteed to be one public list. | Current observation-driven fill is cheap. More worlds improve variance only by consuming simulations; templates previously regressed locally. | Keep observation-driven sampling; do not enable belief templates. |
| Particle/filter belief update | General imperfect-information game practice; compare ISMCTS's information-set sampling above and hidden-card sampling in collectible-card-game MCTS work | **Partly fits.** A posterior over individual unseen cards can use revealed cards, deck counts, prizes, discard and observed energy. A 60-card archetype prior is not justified by sparse observations. | A bounded counter update is cheap; full particle weighting/resampling adds bookkeeping and can bias all simulations. Expected gain is uncertain. | No new particle filter in this pass; recommended next method after a clean observation-log study. |
| Observation-driven opponent model | Van den Broeck, Driessens & Ramon, *MCTS in poker using expected reward distributions* (2009), [paper](https://starai.cs.ucla.edu/papers/VdBBNAIC09.pdf) | **Fits conceptually.** Opponent actions are not random chance; visible energy, active HP, retreat/evolution choices and attack timing are evidence. It must remain bounded and never invent a deck template. | Feature lookup is negligible; a wrong action model can be worse than neutral sampling. Expected upside is targeted opponent response, not broad strength. | Existing visible observation prior is retained. A richer opponent-action posterior is a follow-up, not silently enabled. |
| PUCT / action priors | Silver et al., *Mastering the game of Go with deep neural networks* (2016), [Nature](https://www.nature.com/articles/nature16961); use only the PUCT selection idea, not a large net | **Fits only as a light prior.** Our visible heuristic can be normalized into PUCT; CPU limits make all-node neural inference unattractive and the RL/value ablations already hurt. | Existing heuristic/softmax prior is effectively free and preserves ~955 simulations. Learned root priors cost CPU and have regressed in local evidence. | Keep network-off PUCT; do not add a neural model. |
| Progressive widening | Couetoux et al., *Continuous Rapid Action Value Estimates* (2011), [PMLR](http://proceedings.mlr.press/v20/couetoux11/couetoux11.pdf); Auger et al., progressive widening discussion in [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/5885/5741) | **Good fit for non-root atomic selections.** It delays weak branches when an action list is large, but root lethal attacks must remain reachable. | Square-root admission is integer bookkeeping only; likely preserves depth and gives high-prior actions more visits. It can starve a creative low-prior action, so it needs a paired gate. | **Test 1:** bounded non-root progressive widening, `CABT_PROGRESSIVE_WIDENING=1`. |
| RAVE / AMAF | Gelly & Silver, *Monte-Carlo Tree Search and Rapid Action Value Estimation in Computer Go* (2011), [paper](https://www.cs.utexas.edu/~pstone/Courses/394Rspring11/resources/mcrave.pdf); Cazenave, *GRAVE*, [paper](https://www.lamsade.dauphine.fr/~cazenave/papers/grave.pdf) | **Weak fit.** AMAF assumes an action's value transfers across positions; Pokémon card effects, energy attachment targets, evolution stage and turn order violate that assumption more often than Go moves do. | Extra per-simulation action sets and memory are cheap in isolation but can create biased priors under hidden worlds. Expected gain is low/uncertain. | Do not test before simpler gates; keep as a later ablation only. |
| Risk-aware expected reward | Van den Broeck et al. (2009), above; risk-dominance UCT variants such as [UCT-Risk](https://doi.org/10.14257/ijmue.2014.9.10.03) | **Fits selectively.** Prize race and knockout variance matter, but a generic variance penalty can throw away necessary lethal attacks. The evaluator already encodes prize values and has a conservative lethal path. | A true risk term needs outcome samples or calibration. Reusing the current leaf scalar is cheap but not a probability estimate. | Keep lethal/prize handling in the existing evaluator; do not claim a new risk method without data. |
| Stochastic leaf evaluation / learned evaluator | Li et al., *Applying Gradient Boosting Trees and Stochastic Leaf Evaluation to MCTS on Hearthstone* (2020), DOI [10.1109/ICMLA51294.2020.00034](https://doi.org/10.1109/icmla51294.2020.00034); Świechowski et al., [arXiv:1808.04794](https://arxiv.org/abs/1808.04794) | **Not first-line.** The setting is similar, but training data and CPU inference cost are real constraints; our ~19k RL net and value blending already showed unstable/slower results. | A small evaluator may help if calibrated, but it reduces simulations and risks overfit to the fixed ladder. | Defer; no large net or value blend. |
| CFR / CFR-lite | Zinkevich et al., *Regret Minimization in Games with Incomplete Information* (2007), [JMLR](https://www.jmlr.org/papers/v8/zinkevich07a.html) | **Poor decision-time fit.** CFR is designed for repeated offline solving of an extensive-form game, while this submission has no GPU and must react to a huge stochastic card state online. | Building an opponent strategy abstraction is substantial; no credible 600-second/197.7 MiB benefit for this fixed deck. | Do not implement. |

## Test order and gate

1. Baseline: current `agents/prob` / network-off adaptive ISMCTS, belief off,
   `CABT_BUDGET_CAP=1.2`.
2. Test the bounded progressive-widening ablation against the same
   `agents/az_netoff` baseline with paired seats and at least 32 games.
3. Require zero invalids/errors and a clear non-negative result. A result below
   55% is not a submission recommendation by itself; a result near 50% is
   inconclusive.
4. If it fails, leave the current live references unchanged. If it wins,
   package and run one verification, then spend at most one submit and poll it.

No method in this map licenses copying chess/Go assumptions: hidden-card
sampling, atomic action legality, prize count and opponent observation are
specific to cabt and remain the controlling design constraints.

## Test 1 result: bounded progressive widening

Implementation: `agents/prob/search_ismcts.py`, enabled only by
`CABT_PROGRESSIVE_WIDENING=1`. Non-root nodes admit one high-prior action first
and grow their frontier as `1 + floor(1.5 * sqrt(N))`; root actions and all
legal attacks remain protected by the existing root policy. This adds no
engine calls and keeps belief templates off.

Smoke test: 2 paired games, 0 errors/invalids, 1-1. The required gate at
`CABT_BUDGET_CAP=1.2` was 24 paired games against `agents/az_netoff`:
**9-15 (37.5%)**, 0 errors/invalids, mean 878.2 simulations. The Wilson
interval was `[21.2%, 57.3%]`, so it is not a promotion despite crossing 50%;
the point estimate is a clear regression from the 23-25 / 47.9% probability
baseline result and much worse than the live net-off reference.

Decision: **reject and leave disabled**. No package or submit was made.

## Test 2 result: bounded observation-driven opponent model

Implementation: `agents/az/belief.py`, enabled by default and disabled with
`CABT_OBS_MODEL=0`.
The model uses public opponent observations (hand/board, discard, revealed
prizes, attached energy, and visible evolution/pre-evolution cards) as
card-local frequency evidence. Repeated evidence can add bounded remaining
copies up to the normal four-copy limit; a singleton cannot select an
archetype or project a full deck. Generic padding prefers an observed Basic
Pokemon and the observed dominant energy. `CABT_BELIEF=0` remains required,
and the ablation forces the learned prior/value scope off for an apples-to-
apples comparison with the network-free ISMCTS reference.

At `CABT_BUDGET_CAP=1.2`, the required N=32 head-to-head against
`agents/az_netoff` produced **18-14 (56.2%)**, 0 errors/invalids, with Wilson
95% `[39.3%, 71.8%]`. This clears the 55% point-estimate gate but is not a
clear Wilson win; treat it as a cautious promotion candidate rather than
settled evidence. No v7 extension was run because this gate took 11.5
minutes and the result already determines the ship decision.

Kaggle poll 2026-08-14: ref `55502590` is **COMPLETE**, publicScore `600.0`. Active slots are `55502590` (600.0, this observation-driven opponent model) and `55491266` (393.4, L4 root-cache). No further submit.
