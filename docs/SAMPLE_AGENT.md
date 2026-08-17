# Sample Agent — Official `sample_submission`

Analysis of the official sample under:

`sample_submission/sample_submission/`

No modifications. This is the canonical submission template.

---

## Layout

```text
sample_submission/sample_submission/
├── main.py          # Entry: agent(obs) -> list[int]
├── deck.csv         # 60 card IDs
└── cg/              # Official SDK + native engine
    ├── api.py
    ├── game.py
    ├── sim.py
    ├── utils.py
    └── cg.dll | libcg.so | libcg-arm64.so | libcg.dylib
```

For Kaggle upload, the archive **top level** must look like this (one nesting level removed):

```text
main.py
deck.csv
cg/...
```

---

## Entry point

**File:** `main.py`

**Function:** `agent(obs_dict: dict) -> list[int]`

The Kaggle Environments `cabt` interpreter calls this callable for the **active** player whenever a selection is required. The function name `agent` is conventional; `env.run([fn, fn])` accepts any callable with the same signature. Submissions are expected to expose the agent as the simulation entry used by the platform (sample uses `agent` in `main.py`).

---

## Execution flow

```text
┌─────────────────────────────────────────────────────────────┐
│ 1. Environment first step (both players ACTIVE)             │
│    observation: select=None, current=None, logs=[]          │
│    agent MUST return deck: list[int] length 60              │
└─────────────────────────────┬───────────────────────────────┘
                              │ decks = [action0, action1]
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. battle_start(deck0, deck1) inside cabt interpreter       │
│    native engine begins SetupGame                           │
└─────────────────────────────┬───────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. Loop until result >= 0                                   │
│    yourIndex player status=ACTIVE; opponent INACTIVE        │
│    obs = {select, logs, current, search_begin_input}        │
│    action = agent(obs)   # indices into select.option       │
│    battle_select(action)                                    │
└─────────────────────────────┬───────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. Rewards assigned; visualize_data attached; battle_finish │
└─────────────────────────────────────────────────────────────┘
```

Source of truth for env wiring: official [`cabt.py`](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/cabt/cabt.py).

---

## How the environment calls the agent

From `cabt.py` interpreter behavior:

1. **Deck phase:** `obs["select"] is None` → agent return value is treated as the 60-card deck.
2. **Play phase:** only `state[yourIndex]` is `ACTIVE`; that player’s `action` is passed to `battle_select`.
3. Invalid deck / select → `INVALID` / opponent may receive win reward; timeouts/errors handled similarly.
4. Built-in baselines in the same file: `"random"`, `"first"` (first N option indices).

Agent files on the evaluation server live under:

`/kaggle_simulations/agent/`

The sample already resolves `deck.csv` from CWD or that path.

---

## Sample policy (what it actually does)

```python
def agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return read_deck_csv()  # 60 IDs
    return random.sample(range(len(obs.select.option)), obs.select.maxCount)
```

- Always selects exactly `maxCount` distinct random legal options.
- Does **not** use Search API.
- Does **not** prefer END / attacks / setup nuance (may return empty only if `maxCount==0`).

---

## Required outputs

| Phase | Return type | Constraints |
|-------|-------------|-------------|
| Initial (`select is None`) | `list[int]` | Length **60**; legal deck construction rules (Basics, 4-of, ACE SPEC, valid IDs) |
| In-game | `list[int]` | Each element ∈ `[0, len(option))`; unique; `minCount ≤ len ≤ maxCount` |

Engine validates selection; illegal returns become env `INVALID`.

---

## Observation contract (agent input)

Parsed via `cg.api.to_observation_class`:

| Field | Meaning |
|-------|---------|
| `select` | `SelectData` or `None` (deck phase) |
| `logs` | Events since last decision |
| `current` | `State` or `None` (deck phase) |
| `search_begin_input` | Opaque string for `search_begin` |

`SelectData.option` is the legal action list. Indices into this list are the agent’s actions.

---

## Submission format

Official Overview rules:

| Rule | Value |
|------|--------|
| Archive | `.tar.gz` |
| Create | `tar -czvf submission.tar.gz *` from staging dir |
| Required top-level | `main.py`, `deck.csv` |
| Typical include | `cg/` directory |
| Max size | **197.7 MiB** |
| Daily limit | 5 |
| Active submissions | Latest **2** |
| First check | Self-play validation episode |

**Sample deck composition (IDs):** includes ACE SPEC Maximum Belt `1158`, Kyogre line / Mega Abomasnow line (`721–723`), trainers (`1145`, `1205`, `1227`, `1235`), and many Basic Water Energy `3`.

---

## SDK modules used by the sample

| Import | Use in sample |
|--------|----------------|
| `cg.api.Observation`, `to_observation_class` | Typed obs |
| `cg.api.search_*` | **Not used** by sample (available for stronger agents) |
| `cg.game` | **Not used** by sample (used by env / local scripts) |
| `cg.sim` | Loaded as side effect when importing api (native lib init) |

Importing `cg.api` loads `cg.sim`, which loads the platform binary and calls `GameInitialize()`.

---

## Relation to env baselines

| Agent | Source | Behavior |
|-------|--------|----------|
| Sample `main.py` | Data zip | Random among options; deck from CSV |
| `cabt` `"random"` | kaggle-environments | Same idea; hardcoded default deck list in `cabt.py` |
| `cabt` `"first"` | kaggle-environments | Always indices `0 .. maxCount-1` |

Use sample submission for packaging; use env agents for quick local opponents after installing `kaggle-environments`.
