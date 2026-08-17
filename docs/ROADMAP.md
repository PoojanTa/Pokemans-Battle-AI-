# Development Roadmap

Staged plan for the PTCG AI Battle Challenge Simulation.

Official foundations: sample random agent, cabt Search API, `kaggle-environments`, engine source, card CSVs.

---

## Foundation ready (Stages 1–6)

**Status:** Local scaffold + heuristic + short-horizon Search agent packaged.

| Stage | Status | Where |
|-------|--------|--------|
| 1 — Understand SDK | Done (docs + live `cg.api` smoke) | `docs/*`, sample `cg/` |
| 2 — Run baseline | Done | `scripts/run_local_match.py`, official sample self-play |
| 3 — Eval harness | Done | `scripts/evaluate.py` |
| 4 — Rule-based agent | Done (v0) | `agents/baseline/main.py` |
| 5 — Heuristic agent | Done (v1) | `agents/heuristic/main.py` |
| 6 — Beam / Search API | Done (v2 multi-det + vote) | `agents/search/main.py` (**current best**) |
| 7 — MCTS lite | Tried root-UCB; **did not beat Stage 6** | `agents/mcts/main.py` (kept, not packaged) |

**Best package:** `scripts/package_submission.py` defaults to `agents/search` → `submission/submission.tar.gz`.

**Latest headline metrics (N=50, `--swap`, 0 INVALID):** search **96%** vs `random`, **60–64%** vs `first` (variance ±~4–20pp across batches). Multi-det×4 + vote; Boss’s Orders deck.  
Root-UCB MCTS A/B: **55%** vs first N=40 — not adopted. Loss mining: 0 END-when-ATTACK on losses.  
See README / `experiments/LOOP_NOTES.md`.

**Next:** safer MCTS (only if ≥ search on paired seeds); leaf/eval features from replays; wider deck search at N≥50.

---

## Stage 1 — Understand SDK

**Goal:** Fluent with Observation / Select / Option enums and Game vs Search APIs.

**Do:**

- Read https://matsuoinstitute.github.io/cabt/ (`api`, `game`, `sim`)
- Trace `sample_submission/.../cg/api.py` dataclasses
- Call `all_card_data()` / `all_attack()`; map IDs to `EN_Card_Data.csv`
- Read host rule-diff post #708586

**Exit criteria:** You can explain every field on a live observation and which API mutates the real battle vs search clones.

---

## Stage 2 — Run baseline

**Goal:** Local episode loop works end-to-end.

**Do:**

- Install `kaggle-environments` (`LOCAL_SETUP.md`)
- Run sample `agent` vs `agent`, vs `"random"`, vs `"first"`
- Produce HTML or `visualize_data` dump
- Package and (optionally) submit the **unmodified** sample to validate pipeline

**Exit criteria:** Green local self-play; submission validation episode understood.

---

## Stage 3 — Random agent

**Goal:** Own a controlled random baseline (still official-legal actions only).

**Do:**

- Keep random index sampling but fix seeds for reproducibility
- Log `(context, option_types, chosen)` per decision
- Measure win rate vs `"first"` / `"random"` over N games

**Exit criteria:** Stable eval harness + metrics scripts (your code, not modifying official `cg`).

---

## Stage 4 — Rule-based agent

**Goal:** Explicit priorities for setup and main phase.

**Do:**

- Setup: prefer Active with retreat/HP heuristics; optional bench via `minCount`
- Main: attach energy → evolve → play search supporters → attack if KO possible else END
- Encode OptionType switches (`PLAY`, `ATTACH`, `EVOLVE`, `ATTACK`, `END`, …)
- Never invent options — only filter/rank `select.option`

**Exit criteria:** Beats pure random by a clear margin on fixed deck.

---

## Stage 5 — Heuristic agent

**Goal:** Hand-crafted value features over `Observation.current`.

**Do:**

- Features: prize count, board HP, energy on Active, opponent Active threat, supporter available
- Score each legal option; argmax (or softmax for exploration)
- Deck-specific heuristics using CSV / `CardData`

**Exit criteria:** Consistent wins vs Stage 4 on your primary deck; documented feature list.

---

## Stage 6 — Beam Search

**Goal:** Short-horizon planning with official Search API.

**Do:**

- `search_begin` with simple hidden-info fill (uniform / clone visible counts)
- Expand top-B actions with `search_step`; score leaves with Stage 5 heuristic
- Respect memory: `search_release` / `search_end`
- Start with `manual_coin=False`; cap depth/width for act latency

**Exit criteria:** Improves vs greedy heuristic within timeout budget.

---

## Stage 7 — Monte Carlo Tree Search

**Goal:** Deeper imperfect-information search.

**Do:**

- MCTS over Search states; progressive widening on large option sets
- Determinization of opponent hand/deck/prizes
- Rollout policy = Stage 4/5; parallelize carefully (native lib may not be thread-safe — verify before multi-thread)
- Profile vs `cabt.json` timeouts (`runTimeout` etc.)

**Exit criteria:** Clear Elo gain vs Stage 6 on self-play ladder.

---

## Stage 8 — Replay analysis

**Goal:** Learn from episode traces.

**Do:**

- Save env steps / `visualize` JSON / HTML
- Aggregate: attack frequency, supporter timing, prize pace, blunders (END when lethal attack exists)
- Diff losses against stronger opponents on the Kaggle ladder

**Exit criteria:** Written failure modes feeding Stage 5–7 features.

---

## Stage 9 — Self-play

**Goal:** Population improvement without external labels.

**Do:**

- Local league: pool of checkpoints / heuristic variants
- Matchmaking by rating (mirror Overview Gaussian idea lightly)
- Store replays + ratings under `experiments/`

**Exit criteria:** Automated overnight self-play loop producing newer checkpoints that beat parents.

---

## Stage 10 — Offline RL

**Goal:** Learn a policy/value net from logged decisions.

**Do:**

- Dataset from self-play + public replays (respect Rules / Pokémon Elements use)
- Imitation on expert/heuristic actions; then CQL/IQL/BC+finetune as appropriate
- Encode legal-action masks from `select.option`
- Keep inference under submission RAM/CPU (12.2 GiB / 2 vCPU) and **197.7 MiB** archive

**Exit criteria:** Model agent beats Stage 7 in local eval; fits submission constraints.

---

## Stage 11 — Competition optimization

**Goal:** Ladder performance + reliability.

**Do:**

- Deck optimization over legal card pool (`EN_Card_Data.csv`)
- Ensemble / portfolio of decks if rules allow single deck per submission (one `deck.csv` — optimize that one hard)
- Harden: no exceptions, time budgets, fallback to heuristic on search failure
- Track host discussions for engine/rule updates (#717141, #708586, forum)
- Final two active submissions: “safe” + “aggressive” variants

**Exit criteria:** Stable validation; competitive μ on leaderboard; clean packaging.

---

## Cross-cutting constraints (all stages)

1. Do **not** modify official `cg` binaries/sources except allowed rebuild for local testing.
2. Simulator behavior &gt; paper TCG rules when they conflict.
3. Legal actions only — engine enumerates.
4. Submission size and `/kaggle_simulations/agent/` path awareness.
5. License: competition-use-only for engine & Pokémon Elements.

---

## Suggested near-term order

```text
Stage 5 ✓ → Stage 6 ✓ (multi-det) → Stage 7 root-UCB ✗ (below Stage 6) → Stage 8 replays → deck/RL
```

Priority: raise vs-`first` with leaf features / deck search; only revive MCTS with paired-seed proof ≥ search.
