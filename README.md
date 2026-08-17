# Pokémon TCG AI Battle — Working Foundation

Local development scaffold on top of the **official** cabt / `cg` sample and `kaggle-environments`.
Official Data zip contents under `sample_submission/` and `ptcg_engine/` are left untouched.

> **Full session findings, experiment tables and next steps: [`SESSION_REPORT.md`](SESSION_REPORT.md)**
> — **start at §11**, which supersedes most of the earlier diagnosis, then read
> §0 for the older state and the W1–W5 work orders.
>
> Current base: **`agents/v7`** — correctness fixes banked, but **at parity**
> with `agents/v5` and `agents/v6` in every adequately-powered local test
> (§11.6). `submission/submission.tar.gz` holds v7; the previous v5 build is
> preserved at `submission/submission_v5.tar.gz`.

## Before you run any A/B

**This harness cannot resolve anything below ±17 pp at N = 60, and N = 200 is
not enough either.** cabt's battle RNG is not seedable from Python, so "same
seed" does not pin the deal. Two calibration results, both in
`SESSION_REPORT.md` §11:

* Two *behaviourally identical* agents scored 58.3% and 75.0% over 60 games each
  (§11.5).
* A deck A/B read **54.0% at N = 200** and **46.7% at N = 1000** — the sign
  flipped (§11.12). Its five N = 200 batches ranged from 38.0% to 54.0%.

So: **N ≥ 1000 head-to-head for anything you intend to adopt** — use
`scripts/run_ab.py`, which runs the batches in parallel, pools them and applies
the rule in one command — and write the decision rule down *before* you look.
The rule is **adopt only if the Wilson 95% LOWER bound > 50%**; an upper-bound
rule would have adopted the deck that turned out 3 pp worse. Results in §8–§10
of the report were taken at N = 20–40 and should be treated as unmeasured.

## The one thing to know

The sample deck's two win conditions **print 0 damage** and compute it from
card text:

| Attack | Cost | Printed | Real |
|---|---|---|---|
| Hammer-lanche (Mega Abomasnow ex) | 2 | 0 | discard top 6, 100 per Basic {W} Energy discarded ≈ **330** |
| Riptide (Kyogre) | 1 | 0 | 20 per Basic {W} Energy in the discard pile, then recycles them |

Every agent up to `agents/v6` read printed damage, scored both at 0, and played
Frost Barrier (200 for 3 energy) instead — 8 times out of 8. The 33 Basic {W}
Energy in the deck are not filler, they *are* the damage. See §11.

## Current agents

| Agent | What it is |
|-------|------------|
| `agents/v7/` | **Current best.** v6 + conditional-damage model, fixed determinization fill, engine-probed lethal, quantile lethal commitment. §11 |
| `agents/v7_basics/` | **Rejected.** 10 Basics / 29 Energy. Read +4.0 pp at N=200, then **46.7% `[43.6, 49.8]` at N=1000** — kept as the record of what a false N=200 lead looks like. §11.12 |
| `agents/v7_w6a/`, `agents/v7_w6b/` | **Not adopted.** 10 / 8 Basics paid for in *trainers*, Energy held at 33 so damage is unchanged: **49.5%** and **47.4%** at N=1000. §11.13 |
| `agents/v6/` | v4 world model + v5's corrected ISMCTS tree semantics |
| `agents/v5/` | Thin ISMCTS rewrite; the previously packaged agent (`submission/submission_v5.tar.gz`) |
| `agents/v3/` | Deck-agnostic expectimax; submission 55213654 |
| `agents/search/` | Stage-6/7 agent, Mega-Abomasnow-specific heuristics. Submission 55207427 |
| `agents/v2*/`, `agents/v3_w*/`, `agents/v4/` | Ablation variants used for A/B testing |

Deck: the official sample deck + 2× Boss's Orders. **Twelve constructed
alternatives have now been tested and none beat it** — nine in §4 at low N, and
three more at N=1000 each under a pre-registered rule (§11.12, §11.13). §11
explains why: nothing in the 1267-card pool does more than 330 damage for 2
energy, and Hammer-lanche's 330 *is* the deck's energy density, so every card
you add costs damage. **Treat the deck as closed** unless you have read
§11.13's mechanism note.

## Hard-won gotchas

1. **Kaggle `exec()`s `main.py`.** `__file__` is undefined, *and* a UTF-8 BOM at
   the start of the file is a `SyntaxError` there even though `import` tolerates
   it. `Set-Content -Encoding utf8` in PowerShell writes one. Always run
   `scripts/strip_bom.py` then `scripts/verify_submission.py` before submitting.
2. **Energy density is the damage stat, not a consistency knob.** Hammer-lanche
   deals 600 × (Water-energy fraction of the deck). The sample deck's 33 Basic
   Energy is correct, and *any* card you add at Energy's expense costs ~10
   damage per attack. Cutting to 14 loses ~7 pp (§4.5); trading 4 Energy for 4
   Basic Pokémon loses ~3 pp at N=1000 (§11.12), even though it halves the
   empty-bench rate.
3. **Going first is worth ~30 pp.** The format is a race; tempo beats
   consistency.
4. **Time is not the search bottleneck.** `actTimeout` is 0 with 600 s of
   overage; the old 0.65 s cap was never reached because the search is too small
   to consume it.
5. **Deeper expectimax makes it *worse*.** depth 8 × 200 determinizations loses
   35%/65% to depth 2 × 12. Extra plies expand our own turns with the heuristic
   policy, so they compound policy error. The fix is ISMCTS, not more depth —
   see `SESSION_REPORT.md` §4.7 and work order W1.
6. **Never A/B only in the mirror.** Both decks being the sample Water deck
   makes the Weakness fix provably inert. Measure against foreign decks
   (`agents/v2_zacian2`, `agents/v2_lucario2`, …) — §5.2 shows the sign of the
   result actually flips.
7. **Never A/B only against our own agents, either.** Every panel opponent is a
   fork of the same code, so a shared defect measures 50% forever. Always
   include the built-in `first` policy — it plays a different deck, and it beat
   `agents/v5` 37% of the time (§11.1).
8. **Budget-gate any per-decision engine call.** A correct-in-itself
   `search_step` probe cost 22.5 pp at a 0.5 s budget purely by starving the
   tree of simulations (§11.5).

## Setup

```powershell
.\.venv\Scripts\Activate.ps1
pip install kaggle-environments
```

## Evaluate

Head-to-head is the adoption gate — it measures the two agents against *each
other*, which is what the ladder does, rather than both against a baseline:

```powershell
# One command: 5 x 200 games in parallel, pooled, adoption rule applied.
python scripts/run_ab.py --agent-a agents/v7_w6a --agent-b agents/v7 `
    --batches 5 --games 200 --seed-base 41000
```

A mirror A/B alone cannot see a defect both sides share, which is exactly how
the Hammer-lanche bug survived three sessions. Always also run the foreign gate
and check *what the agent does*, not just whether it won:

```powershell
python experiments/diag_games.py    --agent-dir agents/v7 --opponent first --games 80
python experiments/probe_attacks.py --agent-dir agents/v7 --opponent first --games 12
python scripts/test_damage_model.py
```

`agents/v7` exposes one-factor ablation switches — set any to `0` to disable
that fix and re-measure: `CABT_V7_TEXTDMG`, `CABT_V7_FILL`, `CABT_V7_PROBE`,
`CABT_V7_LETHALQ`, `CABT_V7_DECKOUT`, `CABT_V7_ATTACHFIRST`.

Legacy harnesses (vs the built-in `random` / `first` baselines):

```powershell
python scripts/evaluate.py --games 50 --opponent first --swap
python scripts/paired_ab.py --agent-a agents/search --agent-b agents/v3 --opponent first --games 40 --swap
```

## Deck work

```powershell
python experiments/deck_tools.py agents/v3/deck.csv --describe   # legality + mulligan math
python experiments/build_decks.py --only zacian2                 # build + validate a candidate
python experiments/explore_pool.py --type 3                      # dump the legal card pool
python experiments/rank_attackers.py --mega --sort dmg           # rank attackers
```

## Package and submit

```powershell
python scripts/strip_bom.py
python scripts/package_submission.py --agent-dir agents/v7 --out submission/submission.tar.gz
python scripts/verify_submission.py submission/submission.tar.gz --games 4   # MUST pass
kaggle competitions submit -c pokemon-tcg-ai-battle -f submission/submission.tar.gz -m "..."
```

## Project layout

```text
agents/baseline/     Stage 4 rule cascade
agents/heuristic/    Stage 5 feature-scored MAIN
agents/search/       Stage 6 Search API lookahead
agents/v3/           Stage 8 deck-agnostic expectimax
agents/v4..v6/       ISMCTS lineage
agents/v7/           current best: conditional damage + fixed determinizations
agents/v2*/          A/B ablation variants
scripts/
  h2h.py                 head-to-head A/B with Wilson CI  (mirror adoption gate)
  test_damage_model.py   unit tests for the conditional-damage model
  pool_h2h.py            pool h2h batches into one Wilson interval + adoption rule
  run_ab.py              launch N batches in parallel, pool, apply the rule (use this)
  verify_submission.py   exec()-style load + INVALID/TIMEOUT check
  strip_bom.py           remove UTF-8 BOMs that break exec()
  package_submission.py  build submission.tar.gz
  evaluate.py / paired_ab.py / run_local_match.py
experiments/
  build_decks.py         declarative deck specs -> validated deck.csv
  deck_tools.py          describe + legality check
  explore_pool.py        card pool dumps
  rank_attackers.py      attacker rankings
  probe_obs.py           decisions/game, ms/decision, overage drain
  probe_search_coverage.py  search hit rate and skip reasons
  mine_losses.py         loss decision mining
  diag_games.py          per-game forensics: first player, finish reason, prizes
  probe_attacks.py       which attack the agent picks when several are legal
  probe_heur_vs_search.py  heuristic choice vs final choice
  trace_game.py          full engine event trace of one game
submission/          gitignored build output
```

## Docs

| Doc | Topic |
|-----|--------|
| `SESSION_REPORT.md` | **Diagnosis, all experiments, results, next steps** |
| `docs/LOCAL_SETUP.md` | Local / auth / packaging notes |
| `docs/ROADMAP.md` | Staged plan |
| `docs/SAMPLE_AGENT.md` | Official sample contract |
| `experiments/LOOP_NOTES.md` | Earlier improvement loop notes |
