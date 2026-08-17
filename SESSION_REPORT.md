# Pokémon TCG AI Battle (cabt) — Session Report

All findings, experiments, decisions and results from this improvement session
live in this one file.

Date: 2026-08-03
Workspace: `C:\Users\POOJAN\E Project\Kaggle\The Pokémon Company\pokemon-tcg-ai-battle`

---

## 0. Start here

> **READ §11 FIRST (2026-08-06).** It supersedes most of the diagnosis below,
> and one part of it invalidates a lot of the measurement in §8–§10.
>
> 1. **§11.5 — the benchmark cannot see ±17 pp.** Two *behaviourally identical*
>    agents scored 58.3% and 75.0% over N = 60. The battle RNG is not seedable,
>    so nothing below N ≈ 200 head-to-head is a result. Several conclusions in
>    §8, §9 and §10 were drawn at N = 20–40.
> 2. **§11.2 — the agent scored its own deck's two win conditions at zero.**
>    Hammer-lanche and Riptide print 0 damage and compute it from card text;
>    `agents/v6` therefore played the weaker attack 8 times out of 8. Fixed in
>    `agents/v7`. §11.6 explains why this does *not* show up in any local A/B.
> 3. **§11.9 — 72% of our games start with an empty bench** (measured, not
>    modelled). ~40% of losses end on turn 3 with all prizes still up. This, not
>    search quality, is the dominant loss mode — and it is **still unsolved**.
>    Three decks were built to fix it and all three were tested to N = 1000
>    under a pre-registered rule: paying in Energy **rejected at 46.7%**
>    (§11.12), paying in trainers **47.4% and 49.5%** (§11.13). Holding damage
>    constant is worth ~3 pp, confirming that energy density *is* the damage
>    stat — but extra Basics still buy nothing. **The ship deck is a local
>    optimum on every axis tested.** Do not open another deck experiment without
>    reading §11.13's mechanism note first.
>
> §2.1 ("the deck is a starter deck") and the deck-search programme in §4 / §10
> were arguing about the wrong statistic at an unusable sample size.

**State (older, §1–§10):** submission **55213654** (`agents/v3`) was the ship
candidate. W2 gauntlet harness is built and baselined. W1 ISMCTS (`agents/v4`)
is implemented and A/B'd — directional but **not adopted**. W5a–f were
gauntlet-gated — **none adopted**. W3 learned leaf (`agents/v3_w3`) fit and
A/B'd — **not adopted** (−1.2 pp lean fail, §9). W4 tempo-axis deck sweep
measured — **no deck adopted** (§10).

**The three things that matter most, if you read nothing else:**

1. **Scaling the current search makes it worse.** depth 8 × 200 dets loses
   35%/65% to depth 2 × 12. The expectimax expands our own turns with the
   heuristic policy, so depth compounds policy error. Do not re-tune
   depth/branch — change the algorithm (§4.7, W1).
2. **The public score drifts ±70 points with no code change** (443 → 585.7 →
   519.2, same submission). Never A/B via the leaderboard; only local
   head-to-head with a Wilson interval is usable (§1.1).
3. **Gauntlet (W2) now exists** — `scripts/gauntlet.py`. N = 80 foreign A/Bs
   only resolve ±11 pp; use the panel + paired seats. W5/W3/W4 did not clear
   the gate (§8–§10); next EV is stronger W1 at full budget.

**Work orders remaining:** W1 needs a stronger variant (full eval budget /
no `CABT_BUDGET_CAP`, or better leaf) before re-adopting. W4 tempo decks
measured and closed — no clear gauntlet win (§10). W3 logistic leaf closed
as lean-fail (§9) — do not re-fit the same 11 features without new signal.
W5a–f closed (§8). §6.0 / §6.6 still apply.

**Unfinished / known gaps in this report:**

* The §5.2 conclusion rests on 3 pairings at N = 60–80. It is directional only.
* W5c fixed Hammer-lanche / Riptide printed-0 damage in `agents/v3_w5c` but
  paired gauntlet only +0.8 pp / Metal +2.5 pp — not adoption-clear (§8.1).
* `agents/v2_max` is retained on disk as the counter-example for §4.7; it is
  not a candidate.
* `agents/v4` retained as ISMCTS prototype; default leaf-eval (no rollout).
* `agents/v3_w3` retained with logistic leaf coeffs; lean-fail vs v3 (§9).

---

## 1. Starting position

| Field | Value |
|-------|-------|
| Best agent | `agents/search/` — Search API multi-det ×4, mean+vote, heuristic fallback |
| Deck | Official sample deck + 2× Boss's Orders |
| Local | ~64% vs env `first`, ~96% vs env `random` |
| Kaggle | sub **55207427**, `COMPLETE`, publicScore **585.7** |
| Leaderboard top | 1258.1 (Majkel1337); ~1100–1150 is the strong-team band |

Kaggle submission history (via API):

```
55207427  2026-08-03 08:54  fix: deck path without __file__   COMPLETE  585.7
55196681  2026-08-02 23:30  search multi-det v2               ERROR     -
```

### 1.1 The public score is a *live rating*, not a fixed score

The same submission 55207427 was observed at three different values during this
session:

| Observed | publicScore |
|---|---|
| brief given at session start | ~443 |
| mid-session API read | **585.7** |
| end-of-session API read | **519.2** |

Nothing about the agent changed between those reads. The leaderboard is a
continuously-updated skill rating fed by ongoing pairings, so a single
submission drifts by **±70 points (~25% of the gap we are trying to close)**
purely from ladder noise.

Two consequences that shape everything below:

1. **Never judge a change by comparing publicScore before and after.** The
   drift is larger than any realistic single-change effect. Local head-to-head
   with a Wilson interval is the only usable signal — which is why
   `scripts/h2h.py` exists and why it is the adoption gate.
2. **Only large improvements will register.** Chasing 2–3 pp edges is pointless
   at this noise level; the work orders in §6 are therefore all
   step-change-sized (a different search algorithm, a learned leaf), not
   parameter tuning.

---

## 2. Diagnosis — why ~585 and not 1100+

Three concrete, measurable problems were found. Ranked by impact:

### 2.1 The deck is the sample deck (dominant problem)

`agents/search/deck.csv` decomposed:

| Group | Count |
|-------|-------|
| Basic Pokémon | **6** (4× Snover, 2× Kyogre) |
| Evolution Pokémon | 4× Mega Abomasnow ex |
| Trainers | 17 |
| **Basic {W} Energy** | **33** |

Two fatal properties:

* **Mulligan rate ≈ 47%.** With only 6 Basic Pokémon in 60 cards,
  P(no Basic in the opening 7) = C(54,7)/C(60,7) ≈ **0.469**. Nearly every
  other game starts with a mulligan, handing the opponent extra cards.
* **33 energy = 55% of the deck is a dead draw** once the attacker is fuelled.
  There is no ball-search item, no draw item, and only 12 supporters.

This is a *starter* deck, not a constructed one. The engine exposes the whole
modern card pool — **1267 cards** (1056 Pokémon, 77 Items, 27 Tools,
61 Supporters, 26 Stadiums, 8 Basic + 12 Special Energy) — and deck
construction is unrestricted apart from 60 cards / 4-of / 1 ACE SPEC. Top
teams are certainly building real decks.

### 2.2 Compute budget was ~1% utilised

`cabt.json` sets `actTimeout: 0` with `remainingOverageTime: 600`, i.e. **600
seconds of thinking time per agent per episode**. Instrumented probe
(`experiments/probe_obs.py`, 3 games vs `first`):

```
obs keys: ['current','logs','remainingOverageTime','search_begin_input','select','step']
decisions   24.3 per game
agent time  65 ms per decision, 1.6 s per game
overage     600 -> 597.6 after 3 games
```

The old agent used a hardcoded **0.65 s** cap and in practice spent 65 ms per
decision. Roughly **99.7% of the legal search budget was left on the table.**

### 2.3 Heuristics were hardcoded to one deck, and the leaf eval had a bug

`agents/search/main.py` scored cards through a table of literal card IDs
(`_CID_MEGA_ABOMASNOW`, `_CID_KYOGRE`, …), so any deck change silently
degrades play — which is exactly why earlier deck experiments
(Ultra Ball, Night Stretcher) regressed and were wrongly rejected as bad
*decks* when the *agent* could not read them.

Leaf evaluation also scored the opponent's Active as
`(300 - opp_active.hp) * 0.3`, i.e. it credited us for the opponent simply
*having a low-max-HP Pokémon* rather than for damage we dealt. A fresh 60 HP
Basic scored the same as a 350 HP Mega at 60 HP left.

Attack damage ignored **Weakness (×2)** and Resistance entirely, so lethal
detection was frequently wrong in both directions.

---

## 3. What was built

### 3.1 `agents/v2/main.py` — deck-agnostic search agent

| Change | Rationale |
|--------|-----------|
| All card values derived from `CardData` / `Attack` tables (`_attacker_quality`, `_best_attack`, `_prize_value`) | Deck can be swapped without touching the policy |
| Trainers classified from skill text into `draw / search_pokemon / search_trainer / energy_accel / gust / switch_self / heal / recover / disrupt` | Generic supporter & item timing |
| `_effective_damage()` applies Weakness ×2, Resistance −30 and damage tools | Correct lethal detection |
| Leaf eval rewritten: damage dealt (`maxHp - hp`), prize liability (mega ex = 3 prizes), energy in play, hand size, deck-out risk | Fixes the absolute-HP bug and models the prize race |
| Adaptive time budget from `obs["remainingOverageTime"]` | Uses the 600 s budget instead of 0.65 s |
| Determinizations 4 → 12, branch 4 → 5 | More search per decision now that time allows |
| Opponent hidden-info prior built from *observed opponent cards* instead of mirroring our decklist | Ladder opponents do not play our deck |
| Setup bench filled to 3 instead of 2 | Fewer "no Pokémon left" losses |

Time-budget formula (self-limiting — cannot exhaust the budget):

```python
usable = remainingOverageTime - 60
budget = clamp(usable / 70, 0.15 s, 4.0 s)
```

`CABT_BUDGET_CAP` env var caps it for fast local A/B runs.

### 3.2 New tooling

| File | Purpose |
|------|---------|
| `scripts/h2h.py` | **Head-to-head** A/B — agent A vs agent B directly, seats swapped, Wilson 95% CI. Much better adoption signal than "both vs `first`" |
| `experiments/build_decks.py` | Declarative deck specs → validated `deck.csv` + agent dir; checks 60 cards, 4-of, 1 ACE SPEC, mulligan rate and `battle_start` legality |
| `experiments/explore_pool.py` | Dump the legal card pool by type / keyword / id |
| `experiments/rank_attackers.py`, `rank_single_prize.py` | Rank attackers by damage / damage-per-energy |
| `experiments/deck_tools.py` | Describe + legality-check any `deck.csv` |
| `experiments/probe_obs.py` | Measure obs keys, decisions/game, ms/decision, overage drain |
| `experiments/probe_search_coverage.py` | What fraction of decisions the search actually reaches, and why it skips the rest |
| `scripts/verify_submission.py` | Unpacks the real tar.gz and `exec()`s `main.py` with **no `__file__` bound**, exactly like the eval server, then plays full games checking for INVALID / TIMEOUT |

### 3.3 Candidate decks

Six decks built from `experiments/build_decks.py`, all validated legal by
`battle_start`, all with **12 Basics → 19.1% mulligan** (down from 47%) and
14–16 energy (down from 33).

| Deck | Core | Rationale |
|------|------|-----------|
| `koraidon` | Koraidon ex / Zangoose ex / Bouffalant ex | All-Basic ex, 200 dmg repeatable, 2 prizes |
| `kanga` | Mega Kangaskhan ex | Basic Mega, ~250 avg dmg for 3 **any** energy, draws 2/turn |
| `waterfix` | Snover / Mega Abomasnow ex | Same archetype as the packaged deck, properly built |
| `zacian` | Zacian ex / Genesect ex / Registeel ex | 210 base ×2 vs Metal-weak Mega Abomasnow; self-accelerating |
| `lucario` | Riolu / Mega Lucario ex + Koraidon ex | 270 dmg for only 2 energy, 340 HP |
| `zygarde` | Mega Zygarde ex | Basic version of the Abomasnow profile (310 HP, −30 dmg) |

---

## 4. Results

### 4.1 Deck vs deck, play policy held constant (v2 both sides, 40 games, seats swapped)

Opponent deck is **the packaged sample deck**, i.e. what `agents/search` submits.

| Challenger deck | W / L vs sample | Challenger win rate | Verdict |
|-----------------|-----------------|---------------------|---------|
| `zacian` | 20 / 20 | **50.0%** | even |
| `lucario` | 17 / 23 | 42.5% | inconclusive |
| `koraidon` | 10 / 30 | 25.0% | clearly worse |
| `zygarde` | 2 / 38 | 5.0% | clearly worse |

### 4.2 Full-agent head-to-head vs the current submission (`agents/search` + sample deck)

| Challenger | Games | W / L | Win rate | 95% CI |
|------------|-------|-------|----------|--------|
| `v2` + sample deck | 60 | 28 / 32 | 46.7% | [34.6%, 59.1%] |
| `v2` + `waterfix` | 40 | 18 / 22 | 45.0% | [30.7%, 60.2%] |
| `v2` + `kanga` | 40 | 9 / 31 | 22.5% | [12.3%, 37.5%] |
| `v2` + `koraidon` | 40 | 8 / 32 | 20.0% | [10.5%, 34.8%] |

0 INVALID and 0 errors across every run above (340 games).

### 4.3 Key negative result — rebuilding the deck did not help

The sample deck's Mega Abomasnow ex archetype is genuinely strong and beat four
of the five alternatives, including decks with a 19% mulligan rate against its
own 47%.

Why: Mega Abomasnow ex has **350 HP and Frost Barrier (−30 damage taken during
the opponent's next turn)**. An attacker capped at 200 damage needs **three**
attacks to knock it out (200 − 30 = 170; 170 × 2 = 340 < 350), while Abomasnow
two-shots every 200–310 HP attacker in the challenger decks. The decks built
around 200-damage Basic ex attackers (`koraidon`, `kanga`, `zygarde`) therefore
lose the prize race outright.

The two challengers that did *not* collapse are exactly the two that solve that
math:

* `zacian` — Mega Abomasnow's Weakness is **Metal**, so Zacian ex's 210 becomes
  420 and one-shots it.
* `lucario` — Mega Lucario ex hits for 270 (240 through Frost Barrier), so two
  attacks suffice.

Consistency was never the binding constraint; **damage relative to the
opponent's HP wall** was. This also explains the earlier failed deck
experiments in `experiments/LOOP_NOTES.md` — they changed trainer counts while
leaving the damage math untouched.

### 4.4 Key positive result — the time budget was never the bottleneck either

`v2` @ 0.4 s/decision vs `v2` @ 3.0 s/decision, identical deck, 40 games:

| Config | W / L | Win rate | Wall clock |
|--------|-------|----------|-----------|
| 0.4 s cap | 20 / 20 | 50.0% | 0.8 s/game |
| 3.0 s cap | 20 / 20 | 50.0% | (same episodes) |

40 games finished in **32.6 s total**. The search never reached either
deadline: with `depth=2` and `12` determinizations a decision costs ~10 ms, so
raising the time cap buys literally nothing. The real lever is search *shape*
(depth × determinizations × branch), not the clock.

This retires the "we are leaving 99.7% of the budget on the table" framing from
§2.2: the budget is unused because the *search is too small to consume it*, not
because a timer is cutting it short.

### 4.5 Round 2 — energy density, not card quality

Round 1 cut energy from 33 to 14–16 in every challenger deck. Rebuilding the
same archetypes at sample-level energy density recovered most of the deficit:

| Deck | Energy | Win rate vs sample (N=60) | vs its low-energy round-1 twin |
|------|--------|---------------------------|-------------------------------|
| `lucario2` | 31 | **48.3%** (29/31) | `lucario` 42.5% → **+5.8 pp** |
| `zacian2` | 33 | 43.3% (26/34) | `zacian` 35.0% → **+8.3 pp** |
| `abom4` | 29 | 41.7% (25/35) | `waterfix` 35.0% → **+6.7 pp** |

**Why 33 energy is correct here.** The deck has no energy acceleration and the
attacker needs three energy, and you may attach only one per turn — forever,
including re-fuelling from scratch after every knockout. Energy is therefore
never a dead draw; missing an attach costs a whole turn of damage. The sample
deck's 33 energy is well-tuned, and "reduce energy to 14 like a real
constructed deck" is simply wrong for this format.

### 4.6 Deck decision

**Keep the packaged deck.** Nine constructed decks were tested across two
rounds and none beat it; the best (`lucario2`) is statistically even at 48.3%
with a CI of [39.3%, 63.8%] in the sample deck's favour. Adopting any of them
would be a coin-flip change with no measured upside, which violates
"reliability first".

This also retro-explains the failed deck experiments recorded in
`experiments/LOOP_NOTES.md` (Ultra Ball, Night Stretcher): each one traded
energy or Pokémon count for trainers, which is the losing direction in this
format.

### 4.7 Agent-side A/Bs (identical deck on both sides, seats swapped)

| Change | Games | W / L for challenger | Win rate | Verdict |
|--------|-------|----------------------|----------|---------|
| **Go first vs go second** (`IS_FIRST` answer) | 60 | 12 / 48 for *second* | **20.0%** | going first is **decisively** correct |
| `depth 6 × 64 dets` vs `depth 2 × 12` | 60 | 32 / 28 | 53.3% | nominally better |
| wider search (`maxOptions 64` + search card-selects) | 60 | 31 / 29 | 51.7% | nominally better |
| `v2` policy vs `agents/search` policy | 60 | 28 / 32 | 46.7% | statistically even |
| **`v2_max` (depth 8 × 200 dets, wide) vs `v2`** | 80 | 28 / 52 | **35.0%** `[25.5,45.9]` | **clearly worse — rejected** |
| `v2_max` vs `agents/search` | 80 | 41 / 39 | 51.2% `[40.5,61.9]` | inconclusive |
| **`v3` (final: v2 + wide) vs `v2`** | 60 | 31 / 29 | 51.7% `[39.3,63.8]` | non-negative — adopted |

#### The scaling result is the important negative

Naively spending the 250× compute headroom **backfires**: `v2_max` — depth 8,
branch 8, 200 determinizations, `maxOptions 64` — loses **35.0% / 65.0%** to
plain `v2` at depth 2 × 12 (Wilson 95% `[25.5%, 45.9%]`, unambiguous). Yet the
*same* config is a coin-flip against the weaker `agents/search`.

The mechanism: the deep expectimax expands *our own* future turns using the
**heuristic policy** as the move generator. Each extra ply therefore compounds
policy error rather than reducing it, and the leaf eval is hand-weighted so the
deeper score is more confidently wrong. Depth only pays once the rollout policy
is at least as good as the root policy — which is exactly why the fix is
**ISMCTS with statistics-backed selection** (§6.1) and **a learned leaf**
(§6.3), *not* a bigger expectimax. This is the single most useful thing learned
this session about where the remaining points are.

**Going first is worth ~30 percentage points.** Both agents already answer
`IS_FIRST` with "yes", so this is a *confirmation*, not a gain — but it is by
far the largest single effect measured all session, and it says tempo dominates
this format. Anything that brings the attacker online a turn earlier is the
highest-value axis for future work.

### 4.8 Why local A/Bs understate the v2 changes

Every local A/B above is a **mirror match** — both sides play the sample Water
deck. The Weakness fix is therefore *completely inert locally*:

```
722 Snover             attacks as W, weak to M
723 Mega Abomasnow ex  attacks as W, weak to M
721 Kyogre             attacks as W, weak to L
```

A Water attacker never hits a Water-weak defender in the mirror. On the ladder
it does: **9.7% of the Pokémon pool (99 of 1021) is Weak to Water**, and every
one of those is a 2× damage swing that the old agent's lethal detection could
not see. The same applies to the deck-agnostic card scoring — it cannot pay off
against an opponent playing our own deck.

So a v2 result that is *even* in the mirror is expected to be *ahead* on a
diverse ladder. That asymmetry is the basis for the adoption decision below.

> **This prediction was subsequently tested — see §5.2.** The direction held
> (v3 is relatively better off-mirror than on it) but the magnitude did not:
> the foreign-deck advantage is ~2.5 pp, inside the noise, and the Metal deck
> that should most reward the Weakness fix showed no gain at all. Treat the
> paragraph above as a hypothesis that was only weakly confirmed, not as
> established fact.

### 4.9 A packaging bug that silently breaks submissions

`scripts/verify_submission.py` (new) loads a packaged archive **the way the
eval server does** — `exec(compile(source))` in a namespace with no `__file__`
— and it immediately caught a defect that every other check misses:

```
FAIL: exec(main.py) raised SyntaxError(
  'invalid non-printable character U+FEFF', ('main.py', 1, 1, '﻿"""', ...))
```

PowerShell's `Set-Content -Encoding utf8` writes a **UTF-8 BOM**. Python's
normal `import` machinery strips it silently, so the agent imports fine, passes
`py_compile`, and wins local A/B runs — but `exec()` on the eval server raises
`SyntaxError` on line 1 and the submission lands as **ERROR**. Six generated
agent variants had it.

This is the most plausible explanation for the earlier failed submission
**55196681 ("search multi-det v2") → ERROR**.

Fixed by `scripts/strip_bom.py`, and `verify_submission.py` is now a mandatory
pre-submit gate. Note the local A/B results are unaffected — `scripts/h2h.py`
uses `importlib`, which tolerates the BOM.

---

## 5. Submission

### 5.1 What shipped — `agents/v3`

`agents/v3/main.py` is `agents/v2/main.py` plus exactly the two changes that
measured non-negative, and nothing else:

| Setting | v2 | **v3 (shipped)** | Rejected `v2_max` |
|---|---|---|---|
| `_SEARCH_DEPTH` | 2 | **2** | 8 |
| `_SEARCH_BRANCH` | 5 | **5** | 8 |
| `_SEARCH_DETERMINIZATIONS` | 12 | **12** | 200 |
| `_SEARCH_MAX_OPTIONS` | 16 | **64** | 64 |
| searched contexts | MAIN, SETUP_ACTIVE, SWITCH, TO_ACTIVE, ATTACK | **+ SETUP_BENCH, TO_BENCH, TO_FIELD, TO_HAND, LOOK, EVOLVES_TO** | same as v3 |

Everything else it inherits from v2 and carries over the session's real fixes:
deck-agnostic card scoring (no hardcoded Mega Abomasnow IDs), Weakness ×2 /
Resistance −30 in `_effective_damage`, the corrected leaf eval (damage *dealt*,
not absolute opponent HP), correct `ex`/`megaEx` prize values, the diacritic-
normalising trainer classifier (`_norm`, which is what made Ultra Ball–style
cards playable at all), pre-evolution Basics inheriting 0.80× their evolution's
rank, and the adaptive `remainingOverageTime`-driven time budget.

**Deck: unchanged** — the official sample deck + 2× Boss's Orders. Nine
constructed alternatives across two rounds all lost to it (§4.3, §4.5, §4.6).

**The `v2_max` config was built, tested and thrown away.** It is the reason
this section does not say "depth 8 × 200 determinizations": see §4.7.

### 5.2 The measurement that decided it — mirror vs foreign decks

§4.8 predicted that the mirror understates v3 and that foreign decks would show
it ahead. **That prediction was tested and only half held.** All runs N = 60–80,
seats swapped, `CABT_BUDGET_CAP=0.5`:

| Matchup | Games | `agents/search` | `agents/v3` | Δ (v3 − search) |
|---|---|---|---|---|
| **mirror** — head-to-head, sample deck both sides | 60 | 55.0% | 45.0% `[33.1,57.5]` | **−10.0 pp** |
| vs `v2_lucario2` (Fighting, 2-energy 270 attacker) | 80 | 52.5% `[41.7,63.1]` | 58.8% `[47.8,68.9]` | **+6.3 pp** |
| vs `v2_zacian` (Metal, hits our Weakness for 420) | 80 | 61.3% `[50.3,71.2]` | 60.0% `[49.0,70.0]` | **−1.3 pp** |
| | | **mean foreign 56.9%** | **mean foreign 59.4%** | **+2.5 pp** |
| `v3` vs `v2` (isolates the two adopted changes) | 60 | — | 51.7% `[39.3,63.8]` | non-negative |

**Honest reading: v3 and `agents/search` are indistinguishable at this sample
size.** The sign flips between conditions, every interval overlaps 50%, and the
foreign-deck mean advantage (+2.5 pp) is far inside the noise. The directional
claim in §4.8 survives — v3 is relatively better away from the mirror than in
it — but the effect is much smaller than that argument implied, and the Metal
matchup in particular did *not* reward the Weakness fix the way it should have
(−1.3 pp, when this is the single opponent designed to make Weakness decisive).

Two things follow, and they matter more than the adoption decision:

1. **Something is blunting the Weakness fix.** `v2_zacian` attacks *us* for 420
   through Metal Weakness; our own attacks into it are where knowing Weakness
   should change target selection. A plausible cause is W5c (§6.5) — the greedy
   *lethal check* still uses the un-modelled printed damage, so the agent can
   compute the right damage in the search and still miss the lethal at the
   decision point. Worth confirming with `experiments/mine_losses.py` before
   building anything larger.
2. **N = 80 buys ±11 pp of resolution, which cannot resolve a 2–6 pp effect.**
   Every conclusion in this section is resolution-limited rather than
   effect-limited. This is precisely what work order **W2** (§6.2) exists to
   fix, and combined with the ±70-point ladder drift in §1.1 it is why the
   remaining work orders are all step-change-sized rather than incremental.

### 5.3 Why v3 was submitted anyway

Given the above is a statistical wash, the case for shipping v3 rests on
argument rather than measurement, and should be read that way:

* Every local opponent plays one of *our* decks. On the ladder, **9.7% of the
  Pokémon pool is Weak to Water** and the opponent pool is far more varied than
  a three-deck panel — the condition v3 was built for is not represented in any
  local test.
* `agents/search` scores cards by **hardcoded Mega Abomasnow card IDs**. It has
  no defined behaviour if the meta or our deck ever changes; v3's scoring is
  derived from `all_card_data()`. That is a maintainability argument, and it is
  a precondition for W3/W4 regardless of today's win rate.
* v3 fixes three defects that are wrong *in themselves*, independent of win
  rate: the leaf eval used absolute opponent HP instead of damage dealt,
  `ex`/`megaEx` prize values were conflated, and the accented-text bug meant
  search-your-deck trainers were **never played at all** (§4, error 4).
* The downside is bounded: submissions are additive, 55207427 stays on the
  leaderboard, and `verify_submission.py` passed.

If 55213654 scores clearly below 519.2 once the ladder settles, revert to
`agents/search` and treat §5.2's mirror column as the better predictor.

### 5.4 Package, verification and result

Built with `scripts/package_submission.py --agent-dir agents/v3`:

```
submission/submission.tar.gz   1.90 MiB   (limit 197.7 MiB)
top-level: ['cg', 'deck.csv', 'main.py']   members: 12
```

`scripts/verify_submission.py` — loads the real archive the way the eval server
does, `exec()` with no `__file__` bound:

```
archive top-level: ['cg', 'deck.csv', 'main.py']
exec() with undefined __file__: OK
deck phase: OK (60 ids, 10 distinct)
  game 1: status=['DONE','DONE'] rewards=[1,-1]  steps=19 wall=0.3s overageLeft=[599.8, 599.9]
  game 2: status=['DONE','DONE'] rewards=[1,-1]  steps=17 wall=0.5s overageLeft=[599.7, 599.9]
  game 3: status=['DONE','DONE'] rewards=[-1,1]  steps=36 wall=1.5s overageLeft=[599.2, 599.5]
  game 4: status=['DONE','DONE'] rewards=[-1,1]  steps=40 wall=1.8s overageLeft=[599.3, 599.2]

PASS: 4 games, 0 INVALID/TIMEOUT/ERROR, worst episode 1.8s wall
```

Note `overageLeft` ≈ 599 of 600 — **v3 still uses well under 1% of the time
budget**, exactly as §2.2/§4.4 found. The compute headroom is untouched and W1
is what claims it.

**Result:**

| Field | Value |
|---|---|
| Submission id | **55213654** |
| Submitted | 2026-08-03 14:03 UTC |
| Status | **COMPLETE** (0 INVALID, no crash) |
| publicScore at first read | **600.0** |
| Previous submission | 55207427, COMPLETE, 519.2 (drifting — see §1.1) |

**Do not read 600.0 as a +81 improvement.** It is an exact round number read
minutes after the submission completed, which is the signature of an unsettled
seed rating rather than a played-out one — and §1.1 documents the *same*
submission drifting 443 → 585.7 → 519.2 with no code change. Re-read both
scores after they have accumulated pairings:

```powershell
kaggle competitions submissions -c pokemon-tcg-ai-battle
```

The honest summary of this session's ladder impact is **"reliability preserved,
strength not yet demonstrated"** — the structural fixes are in and verified, but
§5.2 says they are within noise locally, and the ladder has not yet returned a
trustworthy number.

---

## 6. Next steps toward 1200+ — hand-off work orders

Ordered by expected value. The first two are, in my judgement, where the
remaining ~500 points actually live.

**How to read this section.** Everything below is written as an executable work
order for a coding agent: what to build, in which file, what the acceptance gate
is, and what to do if it fails. Nothing here has been implemented — this session
stopped at the point where further gains needed a different *class* of algorithm,
not more tuning. Work the orders top-down; W1 and W2 are prerequisites for
trusting anything after them.

### 6.0 Non-negotiable rules for any future change

Any agent picking this up must keep all of these. They are the reliability
contract, and violating any one of them costs a whole submission cycle.

1. **Only ever return indices that appear in `obs.select.option`.** Never
   fabricate an action index. One INVALID ends the episode as a loss.
2. **`select is None` → return a 60-int legal decklist.** That call is the deck
   phase, not a game decision.
3. **Never rely on `__file__`.** Kaggle `exec()`s `main.py`. Use the existing
   `_deck_candidates()` pattern (`deck.csv`, then
   `/kaggle_simulations/agent/deck.csv`, with the `__file__` probe wrapped in
   `try/except NameError`).
4. **No BOM.** Run `python scripts/strip_bom.py` before every package. See §4.9
   — a BOM imports fine, wins local A/Bs, and lands as `ERROR` on the server.
5. **Single-threaded search.** The native `cg` library is not known to be
   thread-safe; do not add threads or `multiprocessing` around it.
6. **Always pair `search_begin` with `search_release` / `search_end`** in a
   `try/finally`. A leaked handle degrades the whole episode.
7. **Wrap the whole decision in `try/except` with a heuristic fallback.** An
   exception must degrade to a legal move, never propagate.
8. **Adoption gate:** `scripts/h2h.py` at N ≥ 60 with seats swapped, and the
   Wilson 95% lower bound must not fall below 45%. Then
   `scripts/verify_submission.py` must PASS on the packaged archive.
9. **Budget:** 2 vCPU, 12.2 GiB, ~600 s overage per episode, 197.7 MiB package.
   No GPU, no network at eval time — any learned model must ship as weights in
   the archive and run in pure Python / NumPy.

### 6.1 Replace the 1-ply search with a time-budgeted ISMCTS  *(highest value)*

The measured numbers make the case:

| Quantity | Value |
|----------|-------|
| Decisions per episode (our side) | ~25 |
| Time budget per episode | 600 s (`actTimeout: 0`, `remainingOverageTime: 600`) |
| → affordable per decision | **~20 s** |
| Current usage at `depth 2 × 12 dets` | **~10 ms** |
| Current usage at `depth 6 × 64 dets` | ~80 ms |
| Engine throughput (`search_step`) | ~2×10⁴ steps/s (derived from the two rows above, not measured directly) |

There is roughly a **250× compute headroom** that no amount of tuning the
current 1-ply expectimax can absorb — it simply runs out of things to evaluate.
A determinized ISMCTS (UCT over `search_step` children, heuristic rollout,
`evaluate_state` at the leaf) can consume tens of thousands of simulations per
move.

Note the earlier `agents/mcts` failure (55% vs `first`) is *not* evidence
against this: it ran under the old 0.65 s cap, which buys on the order of 50
simulations — far below the point where MCTS beats a good greedy policy. Retry
it at 10–20 s per move before drawing any conclusion.

#### W1 — implementation spec

New file `agents/v4/main.py`, forked from `agents/v3/main.py`. Keep every
helper (`_effective_damage`, `_prize_value`, `_attacker_quality`,
`_profile_deck`, `evaluate_state`, `_opponent_prior`, `choose_action`) —
only the *decision procedure* changes.

```
Node:
  key          : tuple(action_index_path)      # actions are option indices
  N            : visit count
  W            : summed value from root player's view
  children     : dict[option_index -> Node]
  untried      : list[option_index]            # from select.option at this node
  prior        : float                         # heuristic score, for PUCT bias

per decision:
  budget = _time_budget(obs)                   # already implemented in v3
  root = Node()
  while time.time() < deadline and sims < SIM_CAP:
      # 1. determinize once per simulation (not once per batch)
      h = search_begin(obs.search_begin_input, sampled_hidden_info)
      node, path = root, []
      # 2. SELECT while node fully expanded
      while node.untried == [] and node.children:
          a = argmax over children c of
                 c.W/c.N + C_PUCT * c.prior * sqrt(node.N) / (1 + c.N)
          h = search_step(h, a); node = node.children[a]; path.append(a)
      # 3. EXPAND one untried child
      if node.untried:
          a = pop_by_prior(node.untried)       # highest heuristic prior first
          h = search_step(h, a)
          node = node.add_child(a); path.append(a)
      # 4. ROLLOUT with choose_action() until terminal or ROLLOUT_PLIES
      # 5. value = evaluate_state(leaf, root_player) squashed to [-1, 1]
      #    use tanh(score / 400.0); prizes x130 means a 3-prize swing saturates
      # 6. BACKUP along path (single-agent view: no sign flip — evaluate_state
      #    is already from root_player's perspective)
      search_release(h)
  return max(root.children, key=lambda c: c.N)   # robust child, not max value
```

Start with `C_PUCT = 1.4`, `ROLLOUT_PLIES = 12`, `SIM_CAP = 20000`,
budget as in v3 but `_BUDGET_MAX_S = 15.0`.

**Three things that will decide whether this works**, in order:

1. **Determinize per simulation, not per batch.** v2/v3 reuse one
   determinization across all root actions, which correlates the samples. In
   ISMCTS each simulation must draw fresh hidden information, and statistics
   are shared across determinizations at the same tree node. This is the whole
   point of *Information Set* MCTS and is the main reason it should beat the
   expectimax that §4.7 showed gets *worse* with depth.
2. **Robust child (max visits), not max value.** Max-value selection on a
   high-variance stochastic leaf is exactly the failure mode that sank
   `v2_max`.
3. **Rollout policy = `choose_action`, not random.** Random rollouts in a
   60-card TCG are near-noise; the existing heuristic is a strong default
   policy and makes short rollouts informative.

**Instrumentation to add on day one** (otherwise you cannot tell a working
ISMCTS from a broken one): log per decision `sims`, `depth_max`,
`root_visit_distribution`, and `time_used / budget`. If `sims` is under ~500
the tree is too shallow to beat greedy and the result means nothing — that is
precisely what happened to the earlier `agents/mcts` at 0.65 s.

**Acceptance:** `h2h.py --agent-a agents/v3 --agent-b agents/v4 --games 100`
plus the §6.2 gauntlet. Ship only if the gauntlet mean improves and Wilson
lower bound ≥ 45% in the mirror.

**If it fails**, the ranked fallbacks are: (a) raise `ROLLOUT_PLIES` to full
game with `choose_action` on both sides; (b) replace rollout with a direct
`evaluate_state` leaf call (i.e. MCTS-with-eval, no rollout) — cheaper per
sim, so ~10× more sims; (c) go back to v3 and put the effort into W3 instead.

### 6.2 Build a gauntlet benchmark, and stop measuring in the mirror

Every A/B this session was a mirror match, which structurally hides the
improvements that matter most (see §4.8 — the Weakness fix is provably inert in
the mirror and applies to 9.7% of the card pool on the ladder). Local results
therefore *systematically understate* generalisation improvements and
*overstate* deck-specific tuning. §5.2 below shows this concretely: `v3` is
*behind* `agents/search` in the mirror and *ahead* of it against foreign decks.

#### W2 — implementation spec  *(do this before W1; it is the measuring stick)*

New file `scripts/gauntlet.py`. Fixed opponent panel — these already exist and
span the archetypes:

| Opponent dir | Archetype it forces you to beat |
|---|---|
| `agents/search` | the current submission (sample Water deck, old policy) |
| `agents/v2` | same deck, new policy — isolates policy from deck |
| `agents/v2_zacian2` | Metal; hits Mega Abomasnow's Weakness for 420 |
| `agents/v2_lucario2` | Fighting, 2-energy 270 attacker — the tempo deck |
| `agents/v2_koraidon` | Fire aggro |
| `agents/v2_kanga` | Colorless, different prize math |

Report per-opponent W/L plus a **mean win rate across the panel** with a
pooled Wilson interval, and require seats swapped every game (reuse the
`h2h.py` seat-swap logic verbatim). N = 60 per pairing → 360 games ≈ 12 min at
the measured ~1.9 s/game. Emit a one-line CSV row per run into
`experiments/gauntlet_log.csv` so results accumulate across sessions.

**Also add a paired-seed mode.** `h2h.py` currently swaps seats but does not
pin the deal. Passing the same seed to both orderings of a pairing halves the
variance for the same wall time, which matters because every result this
session was CI-limited rather than effect-limited.

### 6.3 Learn the leaf evaluation

Search quality is capped by `evaluate_state`, which is currently hand-weighted
(prizes ×130, damage ×0.35, energy ×14, …). Those weights were set by hand and
never fit — and §4.7 shows a mis-specified leaf gets *worse* the deeper you
search, so this compounds with W1.

#### W3 — implementation spec

1. `experiments/gen_selfplay.py` — run `agents/v3` against the §6.2 panel,
   and at every one of our decision points dump a feature row plus the game's
   eventual result (`+1` / `−1`) to `experiments/selfplay.parquet`. 2000 games
   ≈ 50k rows, which is ample for a linear model. Store `turn_index` too, so
   you can weight late states more heavily (they are less noisy).
2. Feature vector — start with exactly what `_side_score` already computes, as
   a *difference* (us − them): prizes remaining, total damage on board, energy
   attached, bench count, hand size, deck size, active HP fraction, best
   attacker quality in play, `_holds_key_piece`, and whether we are the player
   to move.
3. Fit **logistic regression** first (scikit-learn, then export the ~15
   coefficients as a Python literal — no runtime dependency, no model file).
   Only if that clearly helps, try a depth-3 GBM exported as nested `if`s or a
   small NumPy tensor. **Do not ship a pickle** — version skew on the eval
   server is a silent `ERROR`.
4. Replace `evaluate_state`'s body with `w · features` and keep the old one
   behind a flag for A/B.

**Acceptance:** same gate as W1. Expect this to be worth more *after* W1 than
before it, because a deeper search amplifies leaf quality in both directions.

### 6.4 Attack the tempo axis directly

Going first is worth **30 percentage points** (§4.7) — the largest effect
measured all session. This format is a race, so the highest-value deck work is
not consistency but *attacking one turn sooner*:

* 2-energy attackers (Mega Lucario ex's Mega Brave, 270 for `FF`) — `lucario2`
  was already the best challenger at 48.3%.
* Extra-attach effects (Waitress, Powerglass, Registeel ex's Regi Charge) which
  break the one-manual-attach-per-turn limit.
* Search the deck-space *along this axis* with `experiments/build_decks.py`
  rather than along the consistency axis, which is now known to be a dead end.

#### W4 — implementation spec

Add a `--sweep` mode to `experiments/build_decks.py` that enumerates decks
along a **turns-to-first-attack** objective rather than by hand:

```
score(deck) = P(attack by turn 2) * 3 + P(attack by turn 3) * 1
              - mulligan_rate * 2
```

Estimate the probabilities by Monte-Carlo dealing 10 000 opening hands +
draws against the deck's own energy/attacher counts — no engine needed, so it
runs in seconds and can sweep thousands of candidate lists. Then take the top
10 by that score, build them with the existing validator, and run them through
the §6.2 gauntlet. This inverts the failed approach of §4.3/§4.5, which
searched the *consistency* axis and found nothing.

Constraint that killed every candidate so far, and which the sweep must
respect: **Mega Abomasnow ex has 350 HP and Frost Barrier (−30 damage taken)**,
so a 200-damage attacker needs three attacks while it needs two. The only
survivors were Metal (Weakness → 420) and Fighting (270 base). Any sweep that
ignores this will rediscover the same dead ends.

### 6.5 Smaller, cheap wins

Each of these is a self-contained change to `agents/v3/main.py`, an hour or
less, and independently A/B-able. Ranked by expected value per unit effort.

| # | Change | Where | Notes |
|---|--------|-------|-------|
| W5a | **Lower `_SEARCH_OVERRIDE_MARGIN`** from 18.0 | `agents/v3/main.py:~65` | Only after determinization count is high — with 200 samples the mean is reliable and a large margin needlessly suppresses the search's own recommendation. Sweep 18 → 12 → 6 → 0 and A/B each. |
| W5b | **Search the remaining decisions** | `search_choose`, the `interesting` set | After the "wide" change MAIN and most card-selects are searched; `DISCARD` and `TO_DECK` still fall through to heuristics, and Ultra Ball–style discards are real decisions. Add them and re-measure — a wider set was *nominally positive* both times it was tried. |
| W5c | **Model conditional attack damage** | `_effective_damage` | Reads printed damage + Weakness/Resistance/tools, but misses text riders ("+120 if one of your Pokémon was Knocked Out", coin-flip multipliers). The search sees the truth after `search_step`; the *greedy lethal check* does not, so the agent misses lethals it could take. Parse the attack text for the common riders, or better: evaluate lethal by calling `search_step` on the attack and reading the resulting state. |
| W5d | **Opponent modelling from observed cards** | `_opponent_prior` | Currently seeds the prior from cards already seen. Extend it to infer the archetype after ~3 observed cards and bias the determinization deal toward that archetype's list. Cheap, and it directly improves every determinization the search draws. |
| W5e | **Prize-trade awareness** | `evaluate_state` | The eval counts prizes but not *prize-trade rate*. Losing a 3-prize Mega to KO a 1-prize Basic is a losing trade even though the prize count looks even. Add a term for `(prizes_we_give_up_per_KO − prizes_they_give_up_per_KO)`. |
| W5f | **Mulligan / opening-hand policy** | `MULLIGAN` context | Not examined at all this session. Worth one probe run to confirm the engine's mulligan handling is what the agent assumes. |

### 6.6 What is *not* worth retrying

Recorded so the next agent does not burn a session rediscovering these:

* **Deeper expectimax.** Measured at −30 pp (§4.7). The problem is structural,
  not parametric — do not re-tune depth/branch.
* **Lower energy counts.** 33 Basic Energy is correct for this format
  (§4.5). Cutting to 14–16 costs 6–8 pp.
* **Consistency-axis deck building** (Ultra Ball, Night Stretcher, more
  trainers). Nine decks, two rounds, none beat the sample deck (§4.3, §4.6).
* **Raising the time cap alone.** 0.4 s vs 3.0 s was exactly 50/50 — the search
  never reaches either deadline (§4.4). Time only matters once W1 exists to
  spend it.
* **Going second.** 20% win rate (§4.7).

---

## 7. Continuation session — W2 gauntlet + W1 ISMCTS (2026-08-03)

Executed work orders in order: W2 → W1. W5/W3/W4 not started (adoption gate
not cleared). **No new Kaggle submission** — v4 does not clearly beat v3.

### 7.1 W2 — `scripts/gauntlet.py`

Fixed opponent panel (`search`, `v2`, `v2_zacian2`, `v2_lucario2`,
`v2_koraidon`, `v2_kanga`), seats swapped, paired-seed mode
(`--agent-a` / `--agent-b` shares opp+seed+seat), CSV log at
`experiments/gauntlet_log.csv`.

```powershell
$env:CABT_BUDGET_CAP='0.5'
python scripts/gauntlet.py --agent agents/v3 --games 40
python scripts/gauntlet.py --agent-a agents/v3 --agent-b agents/v4 --games 20
```

**v3 baseline (N=40/opp, 240 games, `CABT_BUDGET_CAP=0.5`):**

| Opponent | W / L | WR | Wilson95 |
|---|---|---|---|
| search | 16 / 24 | 40.0% | [26.3%, 55.4%] |
| v2 | 20 / 20 | 50.0% | [35.2%, 64.8%] |
| zacian2 | 27 / 13 | 67.5% | [52.0%, 79.9%] |
| lucario2 | 19 / 21 | 47.5% | [32.9%, 62.5%] |
| koraidon | 32 / 8 | 80.0% | [65.2%, 89.5%] |
| kanga | 37 / 3 | 92.5% | [80.1%, 97.4%] |
| **POOLED** | **151 / 89** | **62.9%** | **[56.6%, 68.8%]** |

0 INVALID. Gate (Wilson LB ≥ 45%) PASS. This is the adoption baseline.

### 7.2 W1 — `agents/v4` ISMCTS

Forked from `agents/v3`. Decision procedure only:

* Determinize per simulation; shared tree stats (true ISMCTS)
* PUCT (`C=1.4`), robust child = max visits
* Default leaf = `evaluate_state` squashed (`tanh(score/400)`), i.e. report
  fallback (b) — 12-ply `choose_action` rollouts are too slow to clear ~500
  sims under local caps (`CABT_ISMCTS_ROLLOUT=12` restores them)
* `_BUDGET_MAX_S = 15.0`; expectimax fallback if `sims < 120`
* Instrumentation: `CABT_ISMCTS_LOG=1` → sims / depth_max / visit dist

Throughput (leaf-eval, 1.5 s budget): **~600–950 sims/decision**, depth_max
4–8, 0 search failures in smoke runs.

### 7.3 A/B results — v4 vs v3

**Mirror h2h** (`CABT_BUDGET_CAP=1.5`, leaf-eval, seats swapped):

| Batch | Games | v4 W / v3 W | v4 WR | Wilson95 (v4) |
|---|---|---|---|---|
| seed 20260803 | 60 | 34 / 26 | 56.7% | [44.1%, 68.4%] |
| seed 20260900 | 40 | 20 / 20 | 50.0% | [35.2%, 64.8%] |
| **pooled** | **100** | **54 / 46** | **54.0%** | **[44.3%, 63.4%]** |

Mirror Wilson LB = 44.3% **fails** the ≥45% ship gate (§6.1).

**Paired gauntlet** (N=20/opp, 120 paired trials, same budget):

| Opponent | v3 WR | v4 WR | Δ |
|---|---|---|---|
| search | 30.0% | 65.0% | **+35.0 pp** |
| v2 | 55.0% | 30.0% | −25.0 pp |
| zacian2 | 50.0% | 75.0% | **+25.0 pp** |
| lucario2 | 65.0% | 55.0% | −10.0 pp |
| koraidon | 85.0% | 80.0% | −5.0 pp |
| kanga | 80.0% | 80.0% | 0.0 pp |
| **POOLED** | **60.8%** | **64.2%** | **+3.3 pp** |

Paired delta mean **+3.3 pp**, 95% CI **[−8.2, +14.9]** — inconclusive.
Notable: large gain vs `agents/search` and Metal (`zacian2`); large loss vs
plain `v2` (same deck, expectimax policy). Heterogeneous, not a clean win.

0 INVALID across all W1/W2 games above.

### 7.4 Adoption decision

**Keep `agents/v3` / submission 55213654.** Do not submit v4.

Reasons (all required by §6.0 / §6.1):

1. Mirror Wilson LB 44.3% < 45%.
2. Gauntlet paired CI crosses 0 — not "clearly better".
3. Submitting a +3 pp inconclusive change into ±70 ladder noise is exactly the
   failure mode §1.1 warns against.

`agents/v4` stays on disk for further ISMCTS work (eval-budget runs without
`CABT_BUDGET_CAP`, W3 leaf coeffs inside the MCTS value, longer N).

### 7.5 Remaining work orders

| Order | Status |
|---|---|
| W2 gauntlet | **Done** — harness + v3 baseline |
| W1 ISMCTS | **Implemented, not adopted** |
| W5a–f | **Done** — measured; none adopted (§8) |
| W3 learned leaf | **Done** — lean fail; not adopted (§9) |
| W4 tempo decks | **Done — no deck adopted (§10)** |

---

## 8. Continuation session — W5 cheap wins (2026-08-03)

All runs: paired gauntlet vs `agents/v3`, N=40/opp (240 paired trials),
`CABT_BUDGET_CAP=0.5`, seats swapped. 0 INVALID throughout. **No Kaggle
submit** — nothing clearly beat v3.

### 8.1 W5c — conditional / lethal damage (`agents/v3_w5c`)

**Root cause found:** Mega Abomasnow **Hammer-lanche** and Kyogre **Riptide**
have printed damage **0**; `_effective_damage` early-returned before
Weakness/tools, so greedy lethal ranked them at score 110 and preferred
Frost Barrier (200) / ATTACH / EVOLVE. That is the Metal-thread mechanism:
variable mill damage (E≈300 early) was invisible to the heuristic.

**Fix:** text-rider estimates (mill top-N, discard-pile scaling, energy-discard
scaling, coin EV, stadium/burn riders) + always keep ATTACK options in the
search candidate set + optional `search_step` probe when budget ≥ 1.0s.

| Opponent | v3 WR | w5c WR | Δ |
|---|---|---|---|
| search | 42.5% | 50.0% | +7.5 pp |
| v2 | 57.5% | 47.5% | −10.0 pp |
| zacian2 | 65.0% | 67.5% | +2.5 pp |
| lucario2 | 52.5% | 52.5% | 0.0 pp |
| koraidon | 80.0% | 87.5% | +7.5 pp |
| kanga | 85.0% | 82.5% | −2.5 pp |
| **POOLED** | **63.7%** | **64.6%** | **+0.8 pp** |

Paired mean **+0.8 pp**, 95% CI **[−7.5, +9.2]** — inconclusive.
**Not adopted.** Fix is correct-in-itself; effect is smaller than Metal-thread
hoped. Agent retained on disk.

### 8.2 W5b — search DISCARD / TO_DECK (`agents/v3_w5b`)

Added `DISCARD`, `TO_DECK`, `TO_DECK_BOTTOM` to `search_choose` interesting set.

| | v3 | w5b |
|---|---|---|
| POOLED | 63.3% | 61.3% |
| paired Δ | | **−2.1 pp** CI [−10.3, +6.1] |

**Not adopted** (lean baseline).

### 8.3 W5e — prize-trade leaf term (`agents/v3_w5e`)

Added `(opp_prizes_on_KO − our_prizes_on_KO) × imminence` to `evaluate_state`.

| | v3 | w5e |
|---|---|---|
| POOLED | 61.7% | 42.1% |
| paired Δ | | **−19.6 pp** CI [−27.8, −11.3] |

**Rejected hard.** Gate FAIL. Do not retry this coefficient shape.

### 8.4 W5a — override margin 18 → 12 (`agents/v3_w5a`)

| | v3 | w5a |
|---|---|---|
| POOLED | 63.7% | 63.7% |
| paired Δ | | **+0.0 pp** CI [−7.6, +7.6] |

**Not adopted** (no gain; report already warned margin only helps at high det N).

### 8.5 W5d — archetype energy prior (`agents/v3_w5d`)

After ≥3 observed opponent Pokémon, bias determinization filler energy to
their dominant type.

| | v3 | w5d |
|---|---|---|
| POOLED | 60.0% | 55.8% |
| paired Δ | | **−4.2 pp** CI [−12.6, +4.2] |

**Not adopted** (lean baseline).

### 8.6 W5f — mulligan probe

`choose_yes_no` already mulligans iff hand has **0 Basics** under
`SelectContext.MULLIGAN`. Matches engine context; no policy change tried.

### 8.7 Adoption / ship

**Keep `agents/v3` / submission 55213654.** Do not submit.

| Order | Verdict |
|---|---|
| W5c | inconclusive +0.8 pp (Metal +2.5) — keep on disk |
| W5b | lean fail −2.1 pp |
| W5e | clear fail −19.6 pp |
| W5a | wash 0.0 pp |
| W5d | lean fail −4.2 pp |
| W5f | probe only; no change |

**Next work order:** stronger W1 (ISMCTS at full eval budget without
`CABT_BUDGET_CAP`). W4 tempo decks measured and closed — no adoption (§10).
W3 logistic leaf closed as lean-fail (§9) — do not re-fit the same feature
set without a new signal.

---

## 9. Continuation session — W3 learned leaf (2026-08-03)

Executed §6.3. **No new Kaggle submission** — logistic leaf does not beat v3.

### 9.1 Data collection

`experiments/gen_selfplay.py` — `agents/v3` vs §6.2 panel, feature dump at
every decision, label = episode result (+1/−1). Fast mode: 1 det,
`CABT_BUDGET_CAP=0.08`.

| | |
|---|---|
| Games | 900 (150/opp × 6) |
| Rows | 16 661 (wins only / losses; draws dropped) |
| W/L of collector | 548 / 352 |
| Wall | 781 s |
| Artifacts | `experiments/selfplay.csv`, `.parquet` |

Features (us − them): `d_prizes`, `d_damage`, `d_energy`, `d_bench`, `d_hand`,
`d_deck`, `d_active_hp_frac`, `d_best_attacker`, `holds_key`, `to_move`,
`turn_index`. (`to_move` is always 1 at dump sites → zero weight.)

### 9.2 Model

`experiments/fit_leaf.py` — sklearn `LogisticRegression` (balanced, C=0.5),
sample-weight `√(turn+1)`, StandardScaler inverted to raw-feature coeffs.
**No pickle** — coeffs exported as Python literals + `leaf_coeffs.json`.

| Metric (20% holdout) | Value |
|---|---|
| Accuracy | 64.4% |
| AUC | 0.757 |
| Log loss | 0.581 |

Largest |weights|: `d_energy` +0.34, `d_prizes` −0.23, `d_active_hp_frac` +0.19,
`d_bench` +0.18, `holds_key` +0.16. Leaf score = `400 × logit`.

### 9.3 Agent

`agents/v3_w3` = v3 search + learned `evaluate_state` (hand leaf retained behind
`CABT_LEAF_HAND=1`). W5c lethal fix **not** folded in (isolate leaf A/B).

### 9.4 Paired gauntlet vs v3

N=40/opp, 240 paired trials, `CABT_BUDGET_CAP=0.5`, seed 20260803.
Log: `experiments/gauntlet_w3.txt`.

| Opponent | v3 W/L | v3_w3 W/L |
|---|---|---|
| search | 20/20 | 17/23 |
| v2 | 19/21 | 17/23 |
| zacian2 | 27/13 | 24/16 |
| lucario2 | 20/20 | 26/14 |
| koraidon | 30/10 | 31/9 |
| kanga | 31/9 | 29/11 |
| **POOLED** | **147/93 = 61.3%** | **144/96 = 60.0%** |

| | |
|---|---|
| Paired Δ (w3 − v3) | **−1.2 pp** |
| 95% CI | [−9.6, +7.1] |
| Verdict | inconclusive / lean A |

### 9.5 Adoption / ship

**Keep `agents/v3` / submission 55213654.** Do not submit `v3_w3`.

Reasons (§6.0):

1. Paired CI crosses 0; mean leans toward v3.
2. Pooled WR drops 61.3% → 60.0%.
3. Predictive AUC ≠ search improvement under expectimax (same failure mode as
   mis-specified depth in §4.7 — a differently wrong leaf still compounds).

`agents/v3_w3` stays on disk. Do not re-run the same 11-feature logistic without
new features / labels / blending with hand prizes.

### 9.6 Remaining work orders

| Order | Status |
|---|---|
| W2 gauntlet | **Done** |
| W1 ISMCTS | Implemented, not adopted |
| W5a–f | Measured; none adopted |
| W3 learned leaf | **Done — lean fail, not adopted** |
| W4 tempo decks | **Done — no deck adopted (§10)** |

---

## 10. Continuation session — W4 tempo-axis deck sweep (2026-08-03)

Executed §6.4. Policy fixed at `agents/v3`; deck is the variable.
**No new Kaggle submission** — no challenger clearly beats the ship deck.

### 10.1 Sweep tooling

`experiments/build_decks.py --sweep` enumerates Water Mega / Fighting /
Metal tempo variants (energy ≥ 28; no low-energy or Ultra-Ball consistency
lists per §6.6), scores

```
score = P(atk by T2)*3 + P(atk by T3)*1 − mulligan_rate*2
```

via 10 000-hand Monte Carlo, validates top-10 with `battle_start`, and
materializes `agents/v3_w4_*` with a copy of `agents/v3/main.py`.

Full ranking: `experiments/w4_tempo_sweep.csv` (24 candidates).

MC top (signal only — ignores Abomasnow HP / prize race beyond Weakness):

| Rank | Deck | Score | Line | Notes |
|------|------|------:|------|-------|
| 1–6 | `zacian_*` | ~3.47 | metal | All-Basic, 12 Basics, 2-energy |
| 7 | `lucario_regirock2` | 2.31 | fight | +2 Regirock Basics |
| 8–9 | `water_kyurem2` / `water_kyogre4` | 2.26 | water | +Basics on ship line |
| … | ship `water_base` | 1.62 | water | Current v3 deck |

### 10.2 Unpaired screen (N=20/opp, `CABT_BUDGET_CAP=0.5`, seed 20260804)

| Agent | Pooled W/L | WR | vs ship |
|-------|------------|-----|---------|
| `v3` (ship) | 72/48 | **60.0%** | — |
| `v3_w4_water_kyurem2` | 80/40 | **66.7%** | +6.7 pp screen |
| `v3_w4_lucario_regirock2` | 75/45 | **62.5%** | +2.5 pp screen |
| `v3_w4_water_kyogre4` | 70/50 | 58.3% | −1.7 |
| `v3_w4_zacian_boss4` | 47/73 | 39.2% | FAIL gate |
| `v3_w4_zacian_base` | 43/77 | 35.8% | FAIL gate |

Metal tempo MC winners **collapse** on the gauntlet (same story as §4.5
`zacian2` — Weakness alone does not clear Water Mega). Promoted only the
two positive screens to paired A/B.

### 10.3 Paired A/B vs `agents/v3` (N=40/opp, 240 paired trials, budget 0.5)

| Challenger | v3 pooled | Challenger pooled | Paired Δ | Verdict |
|------------|-----------|-------------------|----------|---------|
| `water_kyurem2` | 65.0% (156/84) | 62.5% (150/90) | **−2.5 pp** [−11.1, +6.1] | lean fail |
| `lucario_regirock2` | 59.2% (142/98) | 62.9% (151/89) | **+3.8 pp** [−4.2, +11.7] | inconclusive (CI crosses 0) |

Unpaired screen for `water_kyurem2` was noise; paired reverses it.
`lucario_regirock2` leans positive but does **not** clear “clearly better”.

### 10.4 Adoption / submit

**Keep `agents/v3` / submission 55213654.** Do not adopt any W4 deck. Do not
submit.

Reasons (§6.0):

1. No paired CI excludes 0 in the challenger’s favour.
2. Best Metal MC decks fail the Wilson ≥45% panel gate outright.
3. W5c stack not applied (optional only if a deck were adopted).

`agents/v3_w4_*` dirs kept on disk for reference.

### 10.5 Lessons for §6.6

* **Turns-to-first-attack MC ≠ gauntlet winrate.** Zacian ranked #1 on tempo
  and finished last on the panel — do not ship on MC score alone.
* Extra Basics on the **ship Water line** (`kyurem2`) looked good unpaired
  and failed paired — treat unpaired N=20 as a filter, not an adoption gate.
* Fighting tempo (`lucario_regirock2`) remains the least-bad challenger
  (+3.8 pp lean) but still unresolved at N=40; chasing more Fighting
  micro-variants is low EV vs full-budget W1.

### 10.6 Remaining work orders

| Order | Status |
|---|---|
| W2 gauntlet | **Done** |
| W1 ISMCTS | Implemented, not adopted — **next: full eval budget** |
| W5a–f | Measured; none adopted |
| W3 learned leaf | Done — lean fail; do not re-fit same 11 features |
| W4 tempo decks | **Done — no deck adopted** |

---

## 11. Continuation session — the deck's win conditions were invisible (2026-08-06)

State at session start: `agents/v5` is what sits in
`submission/submission.tar.gz` (the thin ISMCTS rewrite); `agents/v6` (v4 world
model + v5's tree corrections) was built but never gated. Ladder ~450.

**This session found and fixed the reason every previous A/B came back at 50%.**

### 11.1 The measurement that broke the deadlock

Every A/B in §1–§10 compared our agents against *our own* agents. All of them
shared the same defect, so all of them measured ~50%. The first thing this
session did was play the agent against a **foreign policy** — the built-in
`first` agent, which returns option indices `[0..maxCount-1]` and plays the
environment's own deck — and instrument what each side actually *did*
(`experiments/probe_attacks.py`, `experiments/diag_games.py`).

```
agents/v5 vs first, N=30, seats swapped   ->  63.3%
```

Our full ISMCTS agent beat "always pick option 0" 63% of the time. That is not
a tuning gap.

### 11.2 Root cause — the deck's two real attacks print 0 damage

| Attack | Cost | Printed | Actual |
|---|---|---|---|
| **Hammer-lanche** (Mega Abomasnow ex) | 2 | **0** | discard top 6, 100 per Basic {W} Energy discarded → **~330 expected at 55% energy density** |
| **Riptide** (Kyogre) | 1 | **0** | 20 per Basic {W} Energy in the discard pile, then shuffles them back |
| Frost Barrier (Mega Abomasnow ex) | 3 | 200 | 200, −30 shield next turn |
| Swirling Waves (Kyogre) | 3 | 130 | 130, self-discards 2 Energy |

`_effective_damage` read printed damage. So the agent scored its two win
conditions at **0** and played the weaker, one-turn-slower alternatives.
Measured with `experiments/probe_attacks.py` (12 games vs `first`):

| Agent | Hammer-lanche chosen | Frost Barrier chosen | Riptide | Swirling Waves |
|---|---|---|---|---|
| `agents/v6` | **0 / 8** | 8 / 8 | **0 / 6** | 6 / 6 |
| `agents/v5` | 2 / 7 | 1 / 7 | **0 / 10** | 10 / 10 |

This also explains the whole of §2–§10. The `first` agent picks option 0, which
*is* Hammer-lanche — a policy with no model at all outplayed ours on the single
decision that decides the game. And it explains why W5c (§8.1), which fixed the
text estimate, measured only +0.8 pp: it was gauntleted against a panel of
agents that all shared the bug, on both sides.

**This retires the "the sample deck is a weak starter deck" framing in §2.1.**
33 Basic {W} Energy is not filler — it *is* the damage. Hammer-lanche damage is
600 × (Water-energy fraction of the remaining deck), and 330 average for 2
energy beats anything else in the 1267-card pool at that cost (the highest
printed damage in the entire pool is 330 for 3 energy, Mega Dragonite ex).
§4.6's "keep the deck" conclusion was right for the wrong reason.

### 11.3 Second root cause — determinizations were poisoned

`_fill_hidden` padded our own hidden-card pool up to a fixed 80 cards with
`_fallback_energy_id()` before sampling the predicted deck. That function
returns the **first** card of type 5 in the pool — card id **1, Basic {G}
Energy** — not the Water energy the deck actually runs.

Effect: the modelled Water density of our own deck dropped from ~56% to ~36%,
so inside every search rollout Hammer-lanche dealt ~200 instead of ~330 and the
search *actively vetoed* the correct attack even when the heuristic proposed
it. That is why `agents/v3_w5c`, whose text estimate was correct (measured
315–365 in a live game), still chose Frost Barrier 4/4.

### 11.4 `agents/v7` — what changed

Forked from `agents/v6`. Every change sits behind a `CABT_V7_*` env flag so it
can be ablated one factor at a time.

| # | Change | Where |
|---|---|---|
| 1 | Text-rider damage model (mill-for-damage, discard-pile scaling, self-energy discard, coin EV, stadium/burn riders), parsed once per attack id and cached | `_attack_rider`, `_text_damage_estimate`, `_effective_damage` |
| 2 | `_fill_hidden` pads with the deck's *own* Basic Energy and only when genuinely short; opponent filler uses the energy type they have actually shown | `_our_energy_id`, `_observed_energy_id`, `_fill_hidden` |
| 3 | Engine-truth ATTACK damage via `search_step`, shared by the heuristic anchor, PUCT priors, lethal check and expectimax fallback | `_attack_damage_table`, `_probe_attack_damage` |
| 4 | Lethal commitment uses a **low quantile**, not the mean — mill damage is 100 × Binomial(6, p), so betting a KO on 330 is wrong ~3 times in 4 against a full-HP Mega | `_effective_damage(..., conservative=True)` |
| 5 | Among equally lethal attacks, prefer the one that does not mill our own deck | `choose_main` |
| 6 | Static rider damage for the cached per-card ranking tables, so Mega Abomasnow ex reads as a 270-for-2 attacker instead of 200-for-3 | `_static_attack_damage`, `_best_attack` |
| 7 | ATTACK options are never dropped by the branch cap, at the root or in expansion | `_candidate_actions`, `_root_actions` |
| 8 | Deck-out rail at ≤6 cards (Hammer-lanche mills 6 of our own cards per attack) | `_side_score` |
| 9 | Emergency decklist is legal (v6's fallback was 60 Energy → `battle_start` INVALID → instant loss) | `_EMERGENCY_DECK` |

### 11.5 One-factor ablation — vs `first`, N = 40, identical seeds, `CABT_BUDGET_CAP=0.5`

| Config | W / L | WR | Δ vs v7 |
|---|---|---|---|
| `agents/v6` (baseline) | 25 / 15 | 62.5% | −5.0 pp |
| **`agents/v7` (all fixes)** | **27 / 13** | **67.5%** | — |
| v7 `CABT_V7_TEXTDMG=0` | 23 / 17 | 57.5% | **−10.0 pp** |
| v7 `CABT_V7_FILL=0` | 24 / 16 | 60.0% | **−7.5 pp** |
| v7 `CABT_V7_DECKOUT=0` (graded from 12) | 29 / 11 | 72.5% | +5.0 pp |
| v7 `CABT_V7_ATTACHFIRST=0` | 27 / 13 | 67.5% | 0.0 pp |
| v7 with the `search_step` probe live at a 0.5 s budget | 18 / 22 | 45.0% | **−22.5 pp** |

**Read almost none of this table as real. It is mostly noise, and here is the
measurement that proves it.**

A late ablation added `CABT_V7_BENCHALL`, which changes the setup bench from
"take up to 3" to "take all". Two N = 60 runs against `first` on the same seed
base:

```
CABT_V7_BENCHALL=0   35 / 25   58.3%
CABT_V7_BENCHALL=1   45 / 15   75.0%      <- "+16.7 pp"
```

Then the flag was instrumented. `SelectData.maxCount` never exceeds the option
count, and the option count at `SETUP_BENCH_POKEMON` is the number of Basics
left in hand. Over 20 games the select appeared **twice, both times with one
option**, so `min(maxCount, 3)` and `maxCount` were *the same number every
time*. **The two agents were behaviourally identical and scored 16.7 pp apart.**

That is a direct measurement of this harness's noise floor: **N = 60 unpaired
resolves nothing below about ±17 pp**, because cabt's native battle RNG is not
seedable from Python (`scripts/gauntlet.py` says so) — "same seed" pins the
trial index and the agent-side RNG, not the deal.

Consequences, and they are not optional:

* Every N = 40 row in the table above is inside the noise. The ablation shows
  the fixes are *not harmful*; it does not show what each is worth.
* The same applies retroactively to the N = 20 screens in §10.2 and, more
  weakly, to the N = 40 paired gauntlets in §8 — paired mode shares opponent,
  seed and seat, which helps, but the deal is still unseeded.
* Extending v7 and v6 to N = 120 each against `first` gives **58.3% for both**.
  §11.6 explains why that is the expected result.
* **Nothing below N ≈ 200 head-to-head should be called a result again.**

The one row that survives the noise floor:

* **The `search_step` attack probe is a trap at small budgets.** It costs a
  `search_begin` plus a step — roughly a whole batch of simulations — and at a
  0.5 s per-decision budget it starved the tree for 22.5 pp. It is now gated to
  budgets ≥ 2.0 s and capped at 10% of the decision budget. **Any future probe
  or per-decision engine call must be gated the same way**; this is the easiest
  way to silently destroy the agent while "adding a correct feature".

The graded deck-out penalty (from 12 cards down) leaned −5 pp: teaching the
agent to protect its deck makes it flinch from its own best attack. Softened to
bite only at ≤ 6 cards, where deck-out is genuinely imminent.

### 11.6 Adoption gates — and why the mirror is structurally blind to this fix

| Matchup | Games | Result | Wilson95 |
|---|---|---|---|
| v7 vs `agents/v6`, mirror | 100 | 50 / 50 = **50.0%** | [40.4%, 59.6%] |
| v7 vs `agents/v6`, mirror (earlier batch, probe still ungated) | 80 | 46 / 34 = 57.5% | [46.6%, 67.7%] |
| **pooled** | **180** | **96 / 84 = 53.3%** | **[46.0%, 60.5%]** |
| v7 vs `agents/v5` (what was packaged), mirror | 80 | 38 / 42 = 47.5% | [36.9%, 58.3%] |
| v7 vs `agents/v5`, mirror (second batch) | 120 | 59 / 61 = 49.2% | [40.4%, 58.0%] |
| **pooled** | **200** | **97 / 103 = 48.5%** | **[41.6%, 55.5%]** |
| v7 vs `first` (pooled, 2 seed bases) | 120 | 70 = 58.3% | [49.4%, 66.8%] |
| v6 vs `first` (pooled, same seed bases) | 120 | 70 = 58.3% | — |

0 INVALID and 0 errors in all 720 games above.

**v7 is at parity locally, not ahead — and that is the expected result.** Work
out what the fix actually changes:

| Defender HP | Share of the 1056 Pokémon in the pool | Frost Barrier (200) | Hammer-lanche (~330) |
|---|---|---|---|
| ≤ 200 | **87.1%** | one-shot | one-shot |
| 200 < HP ≤ 330 | **11.3%** | 2 attacks | **one-shot** |
| > 330 | 1.6% | 2 attacks | 2 attacks |

Mega Abomasnow ex is 350 HP — in the 1.6% band. **In the mirror, both attacks
need exactly two hits, so choosing correctly is worth nothing.** With only 2
energy attached Hammer-lanche is the sole legal attack, so even the tempo edge
does not appear. The fix pays exactly where the local panel has no
representation: the 11.3% of the pool it one-shots and Frost Barrier does not,
plus every conditional-damage lethal call against a foreign deck.

This is the same structural blindness as §4.8 (the Weakness fix was inert in the
mirror and applied to 9.7% of the pool). The difference is that this time the
mechanism was *observed* — 0/8 wrong attack choices — rather than argued.

**Honest summary: correctness demonstrated, strength not demonstrated.** The
behavioural defect is real, reproducible and fixed; the win-rate evidence is a
wash at N = 180 in the only conditions this machine can measure.

### 11.7 New tooling

| File | Purpose |
|---|---|
| `experiments/diag_games.py` | Per-game outcome forensics: who went first, finish reason, prize counts, decisions, agent time, chosen option-type histogram. The first harness here that says *why* a game was lost. |
| `experiments/probe_attacks.py` | Which attack the agent picks when several are legal — the probe that found the bug |
| `experiments/probe_heur_vs_search.py` | Separates "damage model wrong" from "search overrode a correct heuristic" |
| `experiments/trace_game.py` | Full engine event trace of a single game |
| `scripts/test_damage_model.py` | Unit tests for the damage model, padding energy, deck-out rail and emergency-deck legality |

### 11.8 Rules to add to §6.0

10. **Never A/B only against our own agents.** A defect shared by both sides is
    invisible in the mirror *and* in the §6.2 gauntlet, because every panel
    member is a fork of the same code. Always include a foreign policy
    (`first` is free, plays a different deck, and is not a strawman — it beat
    `agents/v5` 37% of the time).
11. **Any per-decision engine call must be budget-gated.** See §11.5.
12. **Check what the agent *does*, not only whether it wins.** Three sessions of
    win-rate A/Bs could not see a 0/8 misplay on the game's most important
    decision; one instrumented probe found it in twelve games.

### 11.8b Paired gauntlet on foreign decks — also even

`scripts/gauntlet.py --agent-a agents/v5 --agent-b agents/v7 --games 24
--panel zacian2,lucario2,koraidon,v3,search`, `CABT_BUDGET_CAP=0.5`:

| Opponent | v5 | v7 |
|---|---|---|
| search | 58.3% | 50.0% |
| zacian2 (Metal) | 58.3% | 62.5% |
| lucario2 (Fighting) | 50.0% | 45.8% |
| koraidon (Fire) | 83.3% | 79.2% |
| v3 | 50.0% | 50.0% |
| **POOLED** | **60.0%** `[51.1,68.3]` | **57.5%** `[48.6,66.0]` |

Paired delta −2.5 pp, 95% CI [−13.5, +8.5]. Both clear the Wilson ≥ 45% gate;
neither is distinguishable from the other. Note 24 games per opponent is well
inside the ±17 pp noise floor measured in §11.5 — this run can only rule out a
collapse, which it does.

### 11.9 The dominant loss mode is the opening bench, not the search

`experiments/diag_games.py` over the games behind §11.6 (vs `first`):

| Agent | games ending by turn 5 | of the losses, ending on turn 3 |
|---|---|---|
| v5 | 65% | 10% |
| v6 | 55% | 53% |
| v7 | 58% | 41% |

Turn 3 is the starting player's *second* turn. Six prizes cannot be taken that
fast and a 60-card deck cannot run out, so a turn-3 finish is
`NoActivePokemon` — somebody's last Pokémon was knocked out.

**Measured, not modelled:** instrumenting the `SETUP_BENCH_POKEMON` select over
60 games shows a bench choice is offered in only **17 of 60 games (28%)** — and
in 14 of those 17 there was exactly one option. So

> **72% of our games start with an empty bench**, and 95% start with at most one
> benched Pokémon.

One knockout then ends the game. The combinatorics agree (6 Basics in 60 cards,
7-card hand, conditioned on not mulliganing):

| Basics | mulligan rate | P(exactly 1 Basic \| ≥1) | P(≥2 Basics \| ≥1) | Hammer-lanche E[dmg] if the extra Basics replace Energy |
|---|---|---|---|---|
| **6 (ship deck)** | **45.9%** | **74.1%** (measured 72%) | **25.9%** | **330** |
| 8 | 34.6% | 64.5% | 35.5% | 310 |
| 10 | 25.9% | 55.5% | 44.5% | 290 |
| 12 | 19.1% | 47.1% | 52.9% | 270 |

§2.1 measured the *mulligan* rate (45.9%) and treated that as the consistency
problem. It is the wrong statistic: a mulligan only hands the opponent a card,
whereas a lone Basic loses the game outright, and the lone-Basic rate is far
higher.

The trade-off is real and now quantified in both directions: every Basic added
at the expense of a Basic {W} Energy costs ~10 damage per Hammer-lanche, because
the attack's damage *is* the deck's energy density. That is why the §4 / §10
deck sweeps kept failing — they were paying a damage cost they could not see,
for a consistency gain they could not measure, and judging it at N = 20–40 where
nothing below ±17 pp is visible.

### 11.9b `agents/v7_basics` — the first deck challenger to lean positive

`agents/v7_basics` isolates exactly that one trade, changing nothing else:

| | ship deck | `v7_basics` |
|---|---|---|
| Basic Pokémon | 6 (2 Kyogre, 4 Snover) | **10** (4 Kyogre, 4 Snover, 2 Suicune) |
| Basic {W} Energy | 33 | **29** |
| Hammer-lanche estimate (measured in-engine) | 335 | **294** |
| everything else | — | identical |

```
scripts/h2h.py --agent-a agents/v7_basics --agent-b agents/v7 --games 200
agents/v7 policy on BOTH sides, seats swapped, CABT_BUDGET_CAP=0.5

basics10 wins=108   ship6 wins=92
basics10 win rate = 54.0%   Wilson95=[47.1%, 60.8%]
0 INVALID, 0 errors, 10.0 s/game
```

+4.0 pp, CI crossing 50%. At the time this looked like the best deck result the
project had produced, and the temptation was to call it a lead.

> **It was noise.** Extending to N = 1000 under a pre-registered rule reversed
> the sign: **46.7% `[43.6%, 49.8%]`, rejected.** See §11.12. Read this
> subsection only as a record of what a promising-looking N = 200 result looks
> like when it is wrong.

### 11.10 Ship decision

**`agents/v7` is the recommended base going forward, but it is not a
demonstrated ladder improvement.** The evidence is:

* **For it:** it fixes three defects that are wrong in themselves (§11.2–11.3),
  one of which made the agent play the wrong attack 8 times out of 8; the
  mechanism is directly observed rather than inferred; it is at parity in every
  matchup measured; 0 INVALID across ~1300 games;
  `scripts/verify_submission.py` PASSES on the packaged archive.
* **Against it:** **no measured win-rate gain anywhere.** Mirror vs v5 is 48.5%
  at N = 200; mirror vs v6 is 53.3% at N = 180; the paired foreign-deck
  gauntlet is −2.5 pp; vs `first` it is a dead heat at N = 120 each. §11.6
  explains why the local panel cannot see one — the fix is worth nothing when
  both sides are 350 HP Megas, which is every local game.
* **Also for it:** v7 is the only agent that prices energy density correctly,
  which is a precondition for W6 (§11.9b) — the largest lead left.

`submission/submission.tar.gz` now contains **v7**; the previously packaged v5
is preserved at `submission/submission_v5.tar.gz`. Submitting is a judgement
call under §1.1's ±70-point ladder noise, and the honest framing is "correctness
banked, strength unproven" — the same position as §5.3, but this time with an
observed mechanism behind it rather than an argument.

Reliability check on the packaged archive (`scripts/verify_submission.py`,
`exec()` with no `__file__` bound, `CABT_BUDGET_CAP=1.5`):

```
archive top-level: ['cg', 'deck.csv', 'main.py']   members: 12   1.91 MiB
exec() with undefined __file__: OK      no BOM
6 games, 0 INVALID/TIMEOUT/ERROR, worst episode 52.1 s wall
overageLeft 567-596 of 600
```

Instrumented search health at `CABT_BUDGET_CAP=0.5`: **420–660 simulations per
decision**, tree depth 1–7, 0 determinization failures, budget fully consumed.
At the ladder's real 7.7 s per decision that is roughly 15× more, which is the
regime W1 was always meant to claim and which still has never been A/B'd.

### 11.11 Next work orders, in expected-value order

1. **W6 — DONE and closed (§11.12, §11.13).** Three decks, 3000 games, none
   adopted. Do **not** open another "more Basics" deck experiment. The one
   discriminating test left is whether consistency pays against a *non-fragile*
   opponent (`v2_*` decks run 12 Basics), which the mirror cannot show:
   `python scripts/gauntlet.py --agent-a agents/v7 --agent-b agents/v7_w6a
   --panel zacian2,lucario2 --games 250`. If that is also flat, deck work on
   this axis is finished.
2. **W7 — extend the rider parser.** 158 attacks in the pool print 0 and compute
   damage from text forms `_attack_rider` does not recognise (v7 gives them a
   crude cost-scaled floor). They matter for modelling *opponents*, i.e. every
   ladder game. `experiments/probe_attacks.py` generalises to any deck.
3. **W8 — measure the `search_step` probe at production budget.** It is enabled
   above 2.0 s and capped at 10% of the decision budget, and it has never been
   A/B'd there because an uncapped local game costs minutes. Either measure it
   or set `CABT_V7_PROBE=0` and drop it.
4. **W1 revisited — ISMCTS at full budget.** v7 gets 420–660 simulations per
   decision at `CABT_BUDGET_CAP=0.5` and would get roughly 15× that at the
   7.7 s the ladder actually allows. That curve has still never been measured
   (§6.6 "capped-only wins do not ship" cuts both ways).
5. **Fix the benchmark before trusting any of the above.** The ±17 pp noise
   floor (§11.5) is the real blocker: at N = 200 an A/B still only resolves
   ±7 pp. Options, cheapest first: always run ≥ 200 games; reuse one loaded
   process across games (the current 8–10 s/game is mostly engine setup);
   report paired deltas rather than two independent win rates.

### 11.12 W6 executed — `v7_basics` vs the ship deck at N = 1000

**Decision rule, written down before the extra batches were run** (and before
any of their results were seen), because §11.5 showed how easy it is to read a
story into this harness's noise:

```
adopt   if the pooled Wilson 95% lower bound > 50%
hold    if the interval crosses 50%
reject  if the pooled Wilson 95% upper bound < 50%
```

At N = 1000 that means the pooled win rate must reach ~53.5%. Batch 1 alone
(N = 200) was 54.0%, so this is a genuine test rather than a formality: if that
number was noise around 50%, pooling will pull it back and the rule says hold.

Five batches of 200, seat-swapped, `agents/v7` policy on both sides, distinct
seed bases (31000, 32000, 33000, 34000, 35000), `CABT_BUDGET_CAP=0.5`.
Pooled with `scripts/pool_h2h.py --decide`.

**Result — the deck is REJECTED by the rule.**

| batch | seed base | W / L | WR | Wilson95 |
|---|---|---|---|---|
| 1 | 31000 | 108 / 92 | 54.0% | [47.1%, 60.8%] |
| 2 | 32000 | 83 / 117 | 41.5% | [34.9%, 48.4%] |
| 3 | 33000 | 92 / 108 | 46.0% | [39.2%, 52.9%] |
| 4 | 34000 | 108 / 92 | 54.0% | [47.1%, 60.8%] |
| 5 | 35000 | 76 / 124 | 38.0% | [31.6%, 44.9%] |
| **POOLED** | | **467 / 533** | **46.7%** | **[43.6%, 49.8%]** |

0 INVALID, 0 errors in all 1000 games.

The upper bound is below 50%, so the rule rejects: **10 Basics / 29 Energy is
worse than 6 Basics / 33 Energy, by about 3 pp.** Do not adopt it, and do not
re-run this shape.

Two things to take from this, both more valuable than the deck itself:

1. **Batch 1's +4.0 pp was noise, and this is what catching it looks like.**
   The five N = 200 batches ranged from 38.0% to 54.0% — a 16 pp spread. Had the
   session stopped at batch 1 (which is a larger sample than *any* deck A/B in
   §4, §5 or §10), the report would now claim a +4 pp deck improvement that is
   actually a 3 pp regression. Every deck conclusion in this project drawn at
   N ≤ 200 should be read with that in mind.
2. **It confirms §4.5 for the right reason.** §4.5 found that cutting energy
   costs 6–8 pp and called 33 Basic Energy "well-tuned". §11.2 explains the
   mechanism: Hammer-lanche damage *is* 600 × (Water-energy fraction of the
   deck), so energy is not a consistency/damage trade-off — it is the damage
   stat. Trading 4 Energy for 4 Basics cost 41 damage per attack (measured
   in-engine: 335 → 294) and bought a ~17 pp reduction in empty-bench starts.
   The damage was worth more.

**The empty-bench problem in §11.9 is still real and still unsolved** — 72% of
games start with a lone Basic. What is now ruled out is paying for it in Energy.
The version worth testing next pays for it in *trainers* instead: cut 2 Cyrano
(1205) and 2 of something else for 4 Basics, holding Energy at 33. That keeps
Hammer-lanche at ~330 and still halves the lone-Basic rate. `agents/v7_basics`
is kept on disk as the rejected counter-example.

### 11.13 W6 — pay for Basics in *trainers* instead of Energy

§11.12 rejected paying for extra Basics in Energy, because Hammer-lanche damage
*is* energy density. The obvious follow-up is to pay in trainers and hold Energy
at 33, so consistency improves at **zero damage cost**.

Two variants, both built on `agents/v7` policy, both legal, both verified to
leave Hammer-lanche unchanged:

| Deck | Basics | Energy | Trainers cut | Hammer-lanche | P(lone Basic) | mulligan |
|---|---|---|---|---|---|---|
| `agents/v7` (ship) | 6 | 33 | — | 335 | 74.1% | 45.9% |
| `agents/v7_w6b` | 8 | 33 | 2x Cyrano | **335** | 64.5% | 34.6% |
| `agents/v7_w6a` | 10 | 33 | 2x Cyrano, 2x Boss's Orders | **335** | **55.5%** | 25.9% |
| `agents/v7_basics` (rejected, §11.12) | 10 | 29 | *(paid in Energy)* | 294 | 55.5% | 25.9% |

Added Basics are Kyogre (721, 2 -> 4; 150 HP, and its Riptide scales with the
Energy that Hammer-lanche mills into our own discard) plus 2x Suicune (803) in
the `w6a` variant. `v7_w6a` reproduces the rejected deck's exact consistency
profile with damage held constant, which isolates the question: was §11.12's
rejection caused by the lost damage, or by the extra Basics themselves?

The case for cutting Cyrano first: it searches for "Pokemon {ex}", and Mega
Abomasnow ex is flagged `ex=False / megaEx=True`, so it may not even be a legal
target; and Mega Signal (4x) already does that job as an **Item**, whereas
Cyrano consumes the once-per-turn Supporter slot that Lillie's Determination
(draw 6-8) and Waitress (energy acceleration) compete for. Boss's Orders was cut
second because it gusts a *benched* Pokemon and 72% of games have no bench
(§11.9).

Same pre-registered rule, N = 1000 each, run with the new
`scripts/run_ab.py` (5 x 200 batches in parallel, pooled, rule applied):

**`v7_w6b` (8 Basics, cut 2x Cyrano) — HOLD, leaning negative.**

| batch | W / L | WR | Wilson95 |
|---|---|---|---|
| 51000 | 100 / 100 | 50.0% | [43.1%, 56.9%] |
| 52000 | 96 / 104 | 48.0% | [41.2%, 54.9%] |
| 53000 | 94 / 106 | 47.0% | [40.2%, 53.9%] |
| 54000 | 89 / 111 | 44.5% | [37.8%, 51.4%] |
| 55000 | 95 / 105 | 47.5% | [40.7%, 54.4%] |
| **POOLED** | **474 / 526** | **47.4%** | **[44.3%, 50.5%]** |

0 INVALID. Every batch landed at or below 50% — a far tighter picture than
§11.12's, where batches ranged 38-54%. Swapping 2x Cyrano for 2x Kyogre is worth
about **-2.6 pp**. Cyrano is therefore doing more work than the card-text
argument above credited: either `megaEx` does satisfy "Pokemon {ex}", or the
supporter slot is less contested than assumed.

**`v7_w6a` (10 Basics, cut 2x Cyrano + 2x Boss's Orders) — HOLD, dead even.**

| batch | W / L | WR | Wilson95 |
|---|---|---|---|
| 41000 | 101 / 99 | 50.5% | [43.6%, 57.4%] |
| 42000 | 96 / 104 | 48.0% | [41.2%, 54.9%] |
| 43000 | 90 / 110 | 45.0% | [38.3%, 51.9%] |
| 44000 | 97 / 103 | 48.5% | [41.7%, 55.4%] |
| 45000 | 111 / 89 | 55.5% | [48.6%, 62.2%] |
| **POOLED** | **495 / 505** | **49.5%** | **[46.4%, 52.6%]** |

0 INVALID.

**Neither variant clears the gate. Keep the ship deck. No submission.**

#### What W6 actually settled

The W6 hypothesis was: *§11.12 failed only because it paid in Energy; buy the
same consistency with trainers and it should win.* `v7_w6a` buys **exactly** the
consistency of the rejected deck (lone-Basic 74.1% -> 55.5%, mulligan 45.9% ->
25.9%) at **zero damage cost**, and lands at 49.5%. The hypothesis is false:
extra Basic Pokemon are not worth what they displace, whatever they displace.

Ranking the three deck experiments by what they paid with:

| paid with | Basics | Hammer-lanche | pooled WR vs ship (N=1000) |
|---|---|---|---|
| Energy (§11.12) | 10 | 294 | 46.7% `[43.6, 49.8]` — rejected |
| trainers, 2 cut | 8 | 335 | 47.4% `[44.3, 50.5]` |
| trainers, 4 cut | 10 | 335 | 49.5% `[46.4, 52.6]` |

Holding damage constant is worth ~3 pp (46.7% -> 49.5%), which confirms §11.2's
"energy density is the damage stat". But the residual is still not positive: the
extra Basics themselves buy nothing measurable.

**The most likely mechanism, and it is testable.** Every one of these A/Bs is a
*mirror*: the opponent starts with an empty bench 72% of the time too. Extra
Basics make us robust to a race we are simultaneously making ourselves slower
at, and §4.7 already measured that tempo dominates this format (going first is
worth ~30 pp). Against an equally fragile opponent, killing first beats
surviving.

That predicts consistency should pay against a **non-fragile** opponent. The
`agents/v2_*` decks all run 12 Basics, so the discriminating test is `v7_w6a`
vs `v7` measured against `zacian2` / `lucario2`, paired, ~1000 games:

```powershell
python scripts/gauntlet.py --agent-a agents/v7 --agent-b agents/v7_w6a `
    --panel zacian2,lucario2 --games 250
```

Until that runs, the honest statement is: **the ship deck is a local optimum on
every axis this project has tested, and the 72% empty-bench rate is a real
weakness with no known profitable fix.**
