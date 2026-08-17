# v6 Gap Audit — v5 thin rewrite vs v4/v3 world model

Date: 2026-08-04  
Purpose: Phase 0 artifact for plan `v6 World Model ISMCTS`. Confirms why
`agents/v5` improved locally/ladder but cannot alone close to 1000+, and
names the exact patch sites for `agents/v6`.

## 1. Size / structure

| Agent | Approx LOC | Nature |
|-------|------------|--------|
| `agents/v3` | ~1350 | Expectimax + full world model (ship prior to v5) |
| `agents/v4` | ~1987 | Full v3 helpers + ISMCTS scaffold (flawed tree semantics) |
| `agents/v5` | ~830–1000 | **Thin rewrite** of ISMCTS + simplified helpers |

**Verdict:** Suspicion confirmed. v5 is not a fork of v3/v4.

## 2. Function-level gap (v5 missing vs v4/v3)

| Capability | v3 / v4 | v5 |
|------------|---------|-----|
| `_side_score` (damage dealt, prize liability, energy, deck-out) | Present (`v4` ~944) | **Absent** — crude HP/bench/hand leaf |
| `choose_cardish` (ATTACK/DAMAGE/HEAL/SWITCH contexts) | Present (`v4` ~1010) | **Absent** — mostly `[0]` / `range(min)` |
| `_visible_card_ids` | Present (`v4` ~1208) | **Absent** |
| Observation-driven `_opponent_prior(state)` | Present (`v4` ~1256) | **Hardcoded junk IDs** (721/722/…) |
| Counter-based `_fill_hidden` (decklist − visible) | Present (`v4` ~1280) | **Naive** `decklist[:n]` slice |
| Trainer skill tagging / deck-agnostic MAIN scoring | Rich | Thin stubs |
| Adversarial PUCT (`q_actor = ±q_root`) | **Missing** (always maximize) | Present |
| Prior-ranked non-root candidates | Partial (raw indices then prior-sort) | Better (heuristic candidates first) |
| Value squash | `tanh(raw/400)` | `tanh(raw/800)` |
| Root heuristic guard | **None** | Shipped calibrated guard |

## 3. Why this matters for 1000+

v5 beat v3 (~57.5% mirror N=40, +15pp paired vs `first`) **despite** the weaker
world model. That means corrected tree semantics are valuable, but the leaf,
determinizations, and action priors that feed ISMCTS are systematically wrong
in v5. Deep search on a bad prior amplifies error.

`agents/v4` already has the strong world model; it failed adoption because of
the four semantic flaws below (heterogeneous −25pp vs v2 / +25pp vs Metal).

**Primary bet:** fork v4, apply v5's four corrections → `agents/v6`.

## 4. Patch sites in `agents/v4` → `agents/v6`

### Patch 1 — Adversarial PUCT
- Function: `_puct_select` (~1686)
- Change: add `is_root_player_turn: bool`; use `q_actor = q_root` if root to
  move else `-q_root`.
- Call site: `ismcts_choose` SELECT loop (~1828) — before PUCT, read
  `sobs.current.yourIndex` and set `is_root_turn = (cur_player == root_player)`.

### Patch 2 — Prior-ranked non-root expansion
- Function: `_ensure_expanded` (~1654)
- Change: do **not** seed single-pick candidates as raw `[[i] for i in range(BRANCH)]`.
  Prefer `_candidate_actions` / `_action_prior` ranked sets (same as root),
  always include heuristic pick, then prior-sort `untried`.

### Patch 3 — Calibrated value squash
- Function: `_squash_value` (~1596)
- Change: `tanh(raw / 400.0)` → `tanh(raw / 800.0)`.
- Terminal thresholds: keep `±1e5` clamp (v4 terminals are `±1e6`, so still map
  to ±1). Document that midgame hundreds remain distinguishable across 2–4
  prize swings.

### Patch 4 — Calibrated root guard
- Site: end of `ismcts_choose` (~1908–1923)
- Change: after max-visits child selection, if heuristic key differs:
  - require `best_n >= max(30, int(0.10 * sims))`
  - if `heur_n >= 10` and `best_q < heur_q - 0.08`, keep heuristic
- Do **not** reuse v5's first over-tight guard (25% visit share + forced Q
  advantage) — that made search inert.

### Also keep from v4 (already correct)
- `_BUDGET_MAX_S = 15.0`
- Env: `CABT_ISMCTS_LOG`, `CABT_BUDGET_CAP`, `CABT_ISMCTS_ROLLOUT`
- Expectimax + heuristic fallbacks, try/finally handle release, no `__file__`
  deck path, ship deck identical to v3/v5.

## 5. `yourIndex` transition validation (adversarial semantics)

**Convention used in v6:**
- `root_player = state.yourIndex` at the decision root (the agent to move).
- After each `search_step`, `obs.current.yourIndex` is the player whose select
  is pending (engine perspective: "you" = the selecting player in that search
  state).
- ISMCTS stores **root-player value** in `W` at every node.
- When `cur_player == root_player`, the actor maximizes Q; otherwise the actor
  minimizes root Q via `q_actor = -q_root`.

**Synthetic trace checklist (smoke log with `CABT_ISMCTS_LOG=1`):**
1. At root MAIN: `yourIndex == root_player` → maximize.
2. After END/ATTACK that yields opponent MAIN: `yourIndex != root_player` →
   minimize (adversarial).
3. Nested forced selects (SWITCH/TO_ACTIVE) for the same player keep the same
   maximize/minimize polarity.
4. Never blind sign-flip on ply count alone — only on `yourIndex`.

If logs show opponent nodes frequently selecting actions with highest root Q
under Patch 1 off, that confirms the v4 cooperative bug; with Patch 1 on,
opponent nodes should prefer low root Q.

## 6. Benchmark notes

- Gauntlet panel upgraded to include `v3` and `v5` as strong self-opponents.
- Held-out family: `kanga` — excluded from iteration decisions; checked only at
  final paired gate.
- Compute curve: measure at `CABT_BUDGET_CAP` 0.5 / 1.5 / uncapped; capped-only
  wins do not ship.

## 7. Explicit non-goals (evidence already exists)

Do not reopen: deeper expectimax, W5e prize-trade leaf, W5d energy-only prior,
W4 micro-decks, W3 11-feature logistic on shallow data, thin helper rewrites.
