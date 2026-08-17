# Engine Architecture — `ptcg_engine` / cabt (`ptcgProgram`)

Reverse-engineered from the official competition source under `ptcg_engine/ptcgProgram 22/`. This documents architecture only; it does not modify or reimplement the engine.

Official README name: **Pokémon TCG AI Battle Challenge — Simulator (`ptcgProgram`)**, aka **cabt Engine**.

---

## Overall architecture

```text
                    ┌─────────────────────────────────────┐
                    │  Export.cpp  (C ABI / shared lib)   │
                    │  GameInitialize, BattleStart,       │
                    │  Select, Search*, AllCard, ...      │
                    └───────────────┬─────────────────────┘
                                    │
                    ┌───────────────▼─────────────────────┐
                    │  Api.h / ApiData.h                  │
                    │  apiDataType=1 battle | 2 agent     │
                    └───────────────┬─────────────────────┘
                                    │
                    ┌───────────────▼─────────────────────┐
                    │  BattleData  (Game + State)         │
                    │  init → start → next/step loop      │
                    └───────────────┬─────────────────────┘
          ┌─────────────────────────┼─────────────────────────┐
          ▼                         ▼                         ▼
   SetupProc / GameProc      Select / Options           Effect / Trigger
   turn & phase flow         legal action UI            CardImpl effects
          │                         │                         │
          └─────────────────────────┴─────────────────────────┘
                                    │
                          ToJson / Binary serialize
                          → Observation JSON + search blob
```

**Style:** Almost entirely **header-only C++20** (+ `Export.cpp`). No third-party deps (stdlib only). Built as a **DynamicLibrary** (VS 2022 / v143 / `stdcpp20`).

**Initialization:** `InitializeAll()` (`All.h`) → `InitializeBattleFunction()` (function pointer table) → `CardImpl()` + `InitializeCard()` (card masters).

---

## Main modules

| Module | Files | Responsibility |
|--------|-------|----------------|
| ABI export | `Export.cpp` | Stable C exports for Python `ctypes` |
| API layer | `Api.h`, `ApiData.h`, `ApiJson.h`, `ApiType.h` | Battle start validation, select, search, card JSON |
| Battle session | `BattleData.h` | Owns `Game` + `State`; `init` / `start` / `next` |
| Core state | `State.h`, `PlayerState.h`, `Game.h` | Match state, players, config, RNG, timers |
| Setup | `SetupProc.h` | Shuffle, mulligan, active/bench, prizes |
| Main loop | `GameProc.h` | Turn start/end, main select, attack, checkup |
| Selection UX | `SelectProc.h`, `AddOption.h` | Coins, prizes, energy/tool picks |
| Cards | `Card.h`, `CardImpl.h`, `CreateCard.h`, `InitializeCard.h` | Card masters, instances, IDs |
| Effects | `EffectInstant.h`, `EffectContinual.h`, `EffectProc.h`, `Types.h` | Effect opcodes & processors |
| Triggers | `PullTrigger.h`, `ActivateInfo.h`, `SatisfyCondition.h` | Event-driven abilities |
| Movement | `CardMove.h` | Area transitions |
| Search | `Search.h` | Agent lookahead state pool |
| I/O | `ToJson.h`, `JsonBuilder.h`, `Binary.h` | Observations & serialized search input |
| Logging | `AddLog.h` | Match event log entries |
| Constants | `Core.h` | Deck/prize/hand sizes, energy ID constants |

---

## Game loop

1. **`BattleStart(cards[120])`** (`ApiBattleStart`)
   - Validates each 60-card deck: known IDs, ≤4 non-basic-energy copies by name, ≥1 Basic Pokémon, ≤1 ACE SPEC.
   - Builds `GameConfig` (random seed, `recordLog=true`, `deviceRand=true`).
   - `BattleData::init` materializes 120 card instances into `state.allCard` and player decks.
   - `start()` pushes `SetupGame`; `next()` runs until a player must select.

2. **`GetBattleData`**
   - Builds JSON observation via `ToJsonApi`.
   - Serializes fogged state to Base64 (`search_begin_input`) for Search API.
   - Accumulates visualizer frames.

3. **`Select(indices)`**
   - Writes `state.selected`, validates with `checkPlayerSelect()`.
   - `next()` until next selection (`selectMax > 0`) or finish.

4. **`BattleFinish`**
   - Deletes `ApiData`.

**Internal stepper** (`State::step`):

```text
callFunction()  // pop continuation stack
while not finished:
  if no select pending → callFunction() again
  else clamp min/max to option count → return true (wait for agent)
return false when GameResult != None
```

Continuations are function pointers registered in `FunctionTable` (`BattleData.h`), enabling coroutine-like flow without threads.

---

## Battle / phase flow

**Phases** (`GamePhase`):

| Phase | Meaning |
|-------|---------|
| `Setup` | Opening hands, first player, active/bench, prizes |
| `Main` | Player turn actions |
| `PokemonCheckup` | Between-turn status (poison/burn/sleep/paralyze) |
| `PokemonCheckupEnd` | Transition into next `TurnStart` |

**Typical turn** (`GameProc.h`):

```text
TurnStart
  turn++
  draw 1 (or lose via Deck0 if empty)
  → ToMain → MainSelect
MainSelect
  enumerate legal PLAY / ATTACH / EVOLVE / ABILITY / DISCARD / RETREAT / ATTACK / END
  → SelectedMain
SelectedMain
  END → TurnEnd → TurnEnd2 → PokemonCheckup → PokemonCheckupEnd → TurnStart
  ATTACK → attack resolution → (usually ends turn path)
  other → effect then ToMain again
```

**Safety valves:** `turnActionCount >= 10000` forces turn end; `turn >= 10000` forces draw (`FinishReason::Other`).

---

## Observation generation

Two channels from one truth state:

1. **JSON API observation** (`ToJsonApi` / Python `Observation`)
   - `select` — current `SelectData` (or null at deck-submission step in env)
   - `logs` — events since last selection
   - `current` — fogged `State` for the selecting player
   - `search_begin_input` — Base64 blob for `SearchBegin`

2. **Fogging** (`erasePlayerData` / serialize)
   - Opponent hand contents hidden (`hand` null; `handCount` visible).
   - Face-down prizes / looking cards as `None`.
   - Hidden information restored only via agent-supplied predictions in Search.

---

## Legal actions

Engine **only exposes legal options**. Agents return **indices** into `select.option`.

Validation (`checkPlayerSelect`):

| Error | Meaning |
|------|---------|
| 4 | `len(select)` outside `[minCount, maxCount]` |
| 5 | Index out of range |
| 6 | Duplicate indices |
| 30 | Wrong / broken session pointer |

**Main turn option types** (`OptionType` / `SelectOptionType`): PLAY, ATTACH, EVOLVE, ABILITY, DISCARD, RETREAT, ATTACK, END (+ effect-time CARD/ENERGY/YES_NO/…).

`MainSelect` builds options by checking hand playability, energy attach once/turn, evolution rules, abilities, retreat (status/energy), and attack energy/`canUseFirst` for turn 1.

Setup bench: `minCount` may be **0** → return `[]` to bench nothing (host-confirmed pattern in discussion threads).

---

## Deck loading

`ApiBattleStart(int* cards)` expects **120 ints**: player0[60] + player1[60].

Per-deck checks:

- Every ID ∈ `CardTable`
- Non–Basic Energy: same **name** count ≤ `DECK_SAME_CARD_MAX` (4)
- Exactly one ACE SPEC max (`errorType` 4)
- At least one Basic Pokémon (`errorType` 3)
- Invalid ID → `errorType` 1; too many copies → `errorType` 2

`BattleData::init` places cards into each player’s deck list (order inverted into deck array as implemented).

---

## Card loading

At `GameInitialize` / `InitializeAll`:

1. Register battle continuation functions.
2. `CardImpl()` — large generated/hand-authored card effect implementations.
3. `InitializeCard()` — populate `CardTable` / `AttackTable`.

Runtime instances: `Card` objects in `state.allCard` with `serial`/`moveCounter` identity. Metadata via `CardMaster`.

Python mirrors: `all_card_data()` / `all_attack()` call exported `AllCard` / `AllAttack` JSON.

---

## Win conditions

`FinishReason` / `GameResult` (`State.h`):

| Reason | Meaning |
|--------|---------|
| `Prize0` | Player took all prizes (empty prize list) |
| `Deck0` | Cannot draw at turn start (deck empty) |
| `NoActivePokemon` | No Active and no Bench |
| `Effect` | Card effect victory |
| `Other` | e.g. turn cap draw |

`finishCheck()` scores prize-empty and no-Pokémon-in-play conditions; `setResult` assigns winner/draw.

Python `LogType.RESULT`: `result` 0/1/2 = P0 win / P1 win / draw; `reason` matches above codes.

Env rewards (`cabt.py`): win `+1`, loss `-1`, draw `0`.

---

## State representation

**`Game`:** config, RNG (`mt19937`), timers, scratch lists, response callback.

**`State`:** turn counters, phase, first player, stadium, looking zone, select fields, effect stacks, attack context, both `PlayerState`s, option list, logs, card arena.

**`PlayerState`:** active, bench, prize, hand, deck, trash, attached energy/tool/preEvolution, status flags, turn restriction unions.

Constants (`Core.h`):

| Constant | Value |
|----------|-------|
| `DECK_SIZE` | 60 |
| `PRIZE_SIZE` | 6 |
| `FIRST_HAND` | 7 |
| `BENCH_SIZE_DEFAULT` | 5 |
| `BENCH_SIZE_MAX` | 8 |
| `DECK_SAME_CARD_MAX` | 4 |

---

## Logging

- `GameConfig.recordLog` gates log recording.
- `AddLog.h` helpers (`LogTurnStart`, `LogDraw`, `LogAttack`, `LogResult`, …).
- Exposed to agents as `Observation.logs` (`LogType` enum in `api.py`).
- Visualizer path: `ToJsonVis` frames collected in `ApiData.visData` → `VisualizeData` JSON array.

---

## Configuration

`GameConfig` (`Game.h`):

| Field | Role |
|-------|------|
| `decks[2]` | Card ID arrays |
| `seed` | RNG seed |
| `timeLimit` | Optional wall-clock limit (seconds); 0 = none |
| `recordLog` | Enable event logs |
| `manualCoin` | If true, coin flips become Yes/No selections (Search) |
| `sendDeck` | Deck transmission flag |
| `deviceRand` | Prefer `random_device` for coins when not manual |

Battle API sets `deviceRand=true`; Agent Search sessions can set `manualCoin` via `search_begin(..., manual_coin=True)`.

---

## Search subsystem (agent planning)

`apiDataType == 2` sessions (`AgentStart`):

1. `SearchBegin` — deserialize `search_begin_input`, inject predicted hidden cards (`SearchStartConfig`), clone state into pool (`Search.h`, chunks of 128 states).
2. `SearchStep` — apply select; auto-advance empty selections.
3. `SearchRelease` / `SearchEnd` — free nodes / recycle memory.

Used for MCTS / lookahead without mutating the live battle pointer.

---

## Build notes (official README)

- C++20 (`<ranges>`, `<bit>`, …)
- Visual Studio 2022 (v17.12) — `game.sln`
- Output: platform shared library consumed as `cg.dll` / `libcg.so` / etc.
- License: competition-use-only under `LICENSES/`

See also: official docs https://matsuoinstitute.github.io/cabt/ and host post https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/717141.
