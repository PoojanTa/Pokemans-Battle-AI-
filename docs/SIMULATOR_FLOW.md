# Simulator Flow — One Complete Game

How one official cabt episode executes, from deck submission through terminal reward.

Aligned with:

- Native engine (`ptcg_engine` / `cg` shared library)
- Python `cg.game` / `cg.api`
- `kaggle_environments` `cabt` interpreter

---

## End-to-end diagram

```text
 Player (Agent)
      │
      │  list[int]  (deck OR option indices)
      ▼
 Observation  ──►  (select, logs, current, search_begin_input)
      │
      ▼
 Legal Actions  =  Observation.select.option[]   (engine-enumerated only)
      │
      ▼
 Agent policy
      │
      ▼
 Selected Action  =  indices into option[]
      │
      ▼
 Simulator (BattleStart / Select / step continuations)
      │
      ▼
 Updated State  (+ logs, next select OR result)
      │
      └────────── repeat until result ≥ 0 ──────────┐
                                                     ▼
                                              Rewards / DONE
```

---

## Phase A — Deck selection (environment)

1. Env creates two players with empty observations: `select=None`, `current=None`, `logs=[]`.
2. Both agents are invoked once.
3. Each must return a **60-length** card-ID list.
4. Interpreter calls `battle_start(deck0, deck1)`:
   - Native `BattleStart` validates decks.
   - On failure: `StartData.errorPlayer` / `errorType`; player marked `INVALID`.
   - On success: `Battle.battle_ptr` set; first real observation fetched via `GetBattleData`.

**Direct SDK equivalent (no env):**

```python
from cg.game import battle_start, battle_select, battle_finish
obs, start = battle_start(deck0, deck1)
```

---

## Phase B — Setup (engine-internal)

`BattleData::start` → `SetupGame` continuation chain (`SetupProc.h`), including:

1. Shuffle / opening hands (`FIRST_HAND = 7`)
2. Check for Basic Pokémon / mulligan Yes-No selections
3. Choose who goes first (`SelectContext.IS_FIRST`)
4. Place Active (`SETUP_ACTIVE_POKEMON`)
5. Optional Bench (`SETUP_BENCH_POKEMON`, often `minCount=0` → `[]` allowed)
6. Set 6 Prize cards each
7. Enter first `TurnStart`

Each time the engine needs a decision, `State::step` returns and the env asks **only** `yourIndex` for an action.

---

## Phase C — Observation

For the active selecting player:

| Field | Content |
|-------|---------|
| `current` | Fogged board: your hand visible; opponent hand count only; face-down prizes as null |
| `select` | `type`, `context`, `minCount`, `maxCount`, `option[]`, optional `deck` / `effect` |
| `logs` | Events since previous selection (draws, moves, attacks, coins, …) |
| `search_begin_input` | Serialized full state for Search API clones |

**Legal actions** = `select.option`. There is no separate “illegal move” channel; unlisted moves cannot be chosen.

---

## Phase D — Agent decision

Agent returns `list[int]` indices:

```text
0 <= i < len(option)
minCount <= len(indices) <= maxCount
all unique
```

Optional planning (not required for play):

```text
search_begin(obs, predicted_hidden_cards...)
  → SearchState (searchId, child observation)
search_step(searchId, indices)
search_release / search_end
```

Search mutates a **side** session (`AgentStart`), not the live battle pointer.

---

## Phase E — Simulator step

Env / SDK:

```text
battle_select(indices)
  → native Select(battle_ptr, indices, n)
  → state.checkPlayerSelect()
  → data.next() while !finished && selectMax==0
  → GetBattleData → new Observation
```

Inside the engine:

1. Apply selected option (`SelectedMain`, `SelectedSetup*`, effect selectors, …).
2. Run effect processors / triggers / card moves.
3. Auto-resolve segments that need no player input (e.g. non-manual coins).
4. Stop at next selection or terminal state.

---

## Phase F — Turn cycle (conceptual)

```text
TurnStart → draw
    ↓
MainSelect loop (play / attach / evolve / ability / retreat / …)
    ↓
Attack OR End
    ↓
TurnEnd → Pokémon Checkup (status) → next TurnStart
```

Knock Outs → prize selection contexts → possible Active replacement → `finishCheck`.

---

## Phase G — Terminal state

When `current.result >= 0`:

| `result` | Meaning | Env reward |
|----------|---------|------------|
| 0 | Player 0 wins | `[1, -1]` |
| 1 | Player 1 wins | `[-1, 1]` |
| 2 | Draw | `[0, 0]` |

Env marks both `DONE`, attaches `visualize_data()` frames for HTML replay, calls `battle_finish()`.

Win reasons (logs / engine): prizes emptied, deck-out on draw, no Pokémon in play, effects, or turn-cap draw.

---

## Two ways to drive the loop

### 1. Official recommended (cabt docs)

```python
from kaggle_environments import make

env = make("cabt")
env.run([agent, agent])  # or ["random", agent]
html = env.render(mode="html")
```

### 2. Direct Game API

```python
obs, start = battle_start(deck, deck)
while obs["current"]["result"] < 0:
    idx = agent(obs)           # must handle select!=None here
    # In direct mode you must alternate by yourIndex yourself if both are scripts
    obs = battle_select(idx)
battle_finish()
```

For two different agents without the env, branch on `obs["current"]["yourIndex"]` and call the matching policy each step.

---

## Invariants to remember

1. **Engine is the rules authority** (see discussion #708586).
2. Agents never invent actions — only pick among offered options (+ initial deck).
3. Hidden info stays hidden unless you model it via Search predictions.
4. `select is None` happens only for the **deck** handoff in the env protocol (not mid-game).
5. Self-play validation runs before ladder matchmaking on submit.

---

## Mapping to competition language

| Competition term | Implementation |
|------------------|----------------|
| Simulator / cabt Engine | Native `cg` + `ptcgProgram` |
| Observation | JSON from `GetBattleData` |
| Action | `list[int]` option indices (or deck) |
| Episode | One `env.run` / one `BattleStart…Finish` |
| Skill rating | Kaggle ladder Gaussian updates (Overview) |
