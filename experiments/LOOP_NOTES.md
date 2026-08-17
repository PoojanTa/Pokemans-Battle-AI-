# Autonomous improvement loop notes

Prior best: search **64%** vs `first`, **96%** vs `random` (N=50 confirm).

## Kept

- Multi-sample hidden fill (`rng.shuffle` pool) ×4 determinizations
- Aggregate: mean leaf score + soft vote across dets; consensus lowers override margin
- Fixed `root_player` leaf evaluation (no regression of prior bug)
- Boss’s Orders Water Mega deck unchanged
- Budgets: depth=2, branch=4, 0.65s, override margin 18
- `agents/mcts/` Root-UCB prototype kept as **failed A/B** (not packaged)

## Reverted / failed

| Idea | Result |
|------|--------|
| Deep expectimax expand (Stage-7) | ~46% vs first N=50 |
| Night Stretcher×2 (−2 energy) | 60% N=20 → **42%** N=50 |
| Ultra Ball / Switch swaps | ≤50% N=20 vs first |
| Root-UCB / PUCT MCTS (`agents/mcts`) | **55%** vs first N=40 (×2 configs); 90% vs random — below search |
| MAIN: attack before ability (tempo) | 58% N=50 vs first — reverted |
| PLAY floor 130 when fueled+attack | 57.5% N=40 — reverted |

## Replay / loss mining

- Tool: `experiments/mine_losses.py` (logs MAIN decisions on losses)
- N=24 vs `first`: **0** END-when-ATTACK; loss types dominated by ATTACH/PLAY/ATTACK
- Insight: losses look like board/prize races, not END blunders; naive MAIN priority swaps hurt

## Headline after loop

| Opponent | N | W/D/L | Win% | Notes |
|----------|---|-------|------|-------|
| first (prior confirm) | 50 | 32/0/18 | **64%** | packaged baseline |
| first (restored A) | 50 | 21/0/29 | 42% | variance spike |
| first (restored B) | 50 | 30/0/20 | **60%** | in-band |
| random (restored) | 50 | 48/0/2 | **96%** | holds |
| mcts first | 40 | 22/0/18 | 55% | rejected |
| mcts random | 40 | 36/0/4 | 90% | rejected |

0 INVALID throughout.

**Package:** `submission/submission.tar.gz` from `agents/search` (unchanged winner).

---

## 2026-08-03 W2/W1 continuation (see SESSION_REPORT §7)

### Gauntlet v3 baseline (N=40/opp)

POOLED 151/89 = **62.9%** [56.6%, 68.8%]. Log: `experiments/gauntlet_log.csv`.

### v4 ISMCTS (leaf-eval) vs v3

| Test | Result |
|------|--------|
| Mirror h2h pooled N=100 | v4 **54.0%** [44.3%, 63.4%] — LB < 45%, not adopted |
| Paired gauntlet N=20/opp | v4 64.2% vs v3 60.8%; paired Δ **+3.3 pp** CI [−8.2, +14.9] |
| vs search / zacian2 (paired) | +35 pp / +25 pp |
| vs v2 (paired) | −25 pp |

**Ship remains `agents/v3` / sub 55213654.** No new submit.

---

## 2026-08-03 W5 continuation (see SESSION_REPORT §8)

Paired gauntlet N=40/opp, `CABT_BUDGET_CAP=0.5`, vs `agents/v3`:

| Change | Agent | Paired Δ | Verdict |
|--------|-------|----------|---------|
| W5c conditional/lethal dmg | `v3_w5c` | **+0.8 pp** [−7.5,+9.2]; zacian2 +2.5 | not adopted |
| W5b search DISCARD/TO_DECK | `v3_w5b` | **−2.1 pp** | lean fail |
| W5e prize-trade leaf | `v3_w5e` | **−19.6 pp** | reject |
| W5a margin 18→12 | `v3_w5a` | **+0.0 pp** | wash |
| W5d archetype energy prior | `v3_w5d` | **−4.2 pp** | lean fail |
| W5f mulligan | — | probe only (already: mulligan iff 0 Basics) | no change |

W5c note: Hammer-lanche/Riptide printed **0** was the greedy-lethal bug; fix
correct but gauntlet-inconclusive.

**Ship remains `agents/v3` / sub 55213654.** No new submit.
**Next:** W3 learned leaf or stronger W1 at full budget.

---

## 2026-08-03 W3 learned leaf (see SESSION_REPORT §9)

Data: 900 gauntlet games → 16 661 rows (`experiments/selfplay.csv`).
Logistic AUC 0.757; coeffs in `agents/v3_w3` + `experiments/leaf_coeffs.json`.

Paired gauntlet N=40/opp, `CABT_BUDGET_CAP=0.5`, vs `agents/v3`:

| | v3 | v3_w3 |
|---|---|---|
| POOLED | 61.3% (147/93) | 60.0% (144/96) |
| paired Δ | | **−1.2 pp** CI [−9.6, +7.1] |

**Not adopted** (lean fail). W5c not stacked.

**Ship remains `agents/v3` / sub 55213654.** No new submit.
**Next:** W4 tempo decks, or stronger W1 at full budget.

---

## 2026-08-03 W4 tempo-axis deck sweep (see SESSION_REPORT §10)

Tooling: `experiments/build_decks.py --sweep` → `w4_tempo_sweep.csv`.
24 candidates; top-10 → `agents/v3_w4_*` (v3 policy, deck varies).
Energy floor 28; no low-energy / Ultra-Ball consistency retries.

### Unpaired screen N=20/opp, budget 0.5

| Deck | Pooled WR | Note |
|------|-----------|------|
| v3 ship | 60.0% | baseline |
| water_kyurem2 | **66.7%** | promoted |
| lucario_regirock2 | **62.5%** | promoted |
| water_kyogre4 | 58.3% | drop |
| zacian_boss4 / zacian_base | 39% / 36% | MC favorites; gauntlet fail |

### Paired N=40/opp vs v3

| Challenger | Paired Δ | Verdict |
|------------|----------|---------|
| water_kyurem2 | **−2.5 pp** [−11.1,+6.1] | lean fail |
| lucario_regirock2 | **+3.8 pp** [−4.2,+11.7] | inconclusive |

**Not adopted.** No submit.

**Ship remains `agents/v3` / sub 55213654.**
**Best agent+deck:** `agents/v3` + current Water Mega + Boss deck.
**Next:** full-budget W1 (ISMCTS without `CABT_BUDGET_CAP` / spend real time).
