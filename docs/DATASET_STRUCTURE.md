# Dataset Structure — PTCG AI Battle Challenge

Official competition data as present in this workspace (Kaggle Data download for [pokemon-tcg-ai-battle](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/data)).

**Do not modify official files.** Treat everything under the competition data paths as Competition Data / Pokémon Elements under the [Competition Rules](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/rules).

---

## Top-level inventory

| Path | Type | Required? | Purpose |
|------|------|-----------|---------|
| `EN_Card_Data.csv` | Card catalog (EN) | **Required** for deck building & card reference | Machine-readable English card metadata (IDs, names, HP, attacks, effects). |
| `JP_Card_Data.csv` | Card catalog (JP) | Optional (same IDs as EN) | Japanese-language card metadata; same card IDs as EN. |
| `Card_ID List_EN.pdf` | Visual card ID reference | Optional | Large illustrated EN card ID list (~138 MB). Useful for human deck building. |
| `Card_ID List_JP.pdf` | Visual card ID reference | Optional | Large illustrated JP card ID list (~182 MB). |
| `ptcg_engine/` | C++ cabt engine source | **Required** for local rebuild / deep engine study | Official battle engine source (`ptcgProgram`), competition-use-only license. |
| `sample_submission/` | Official sample agent + Python SDK + native libs | **Required** for local play & submission template | Random agent, `deck.csv`, and `cg/` ctypes bindings + platform binaries. |

---

## Card data CSVs

### `EN_Card_Data.csv` / `JP_Card_Data.csv`

| Attribute | Value |
|-----------|--------|
| Rows | 2104 (including header) → ~2103 data rows |
| Columns | 17 |
| Encoding | EN: UTF-8-ish Latin text; JP: UTF-8 Japanese |

**Columns (EN header):**

`Card ID`, `Card Name`, `Expansion`, `Collection No.`, `Stage (Pokémon)/Type (Energy and Trainer)`, `Rule`, `Category`, `Previous stage`, `HP`, `Type`, `Weakness`, `Resistance (Type)`, `Retreat`, `Move Name`, `Cost`, `Damage`, `Effect Explanation`

**Why it exists**

- Maps human-readable card text to the integer **Card ID** used by the simulator (`deck.csv`, observations, `all_card_data()`).
- Supports deck construction and offline feature engineering without loading the native library.

**Required?**

- **Required** for development (at least EN). The engine embeds its own card tables in C++ (`CardImpl.h` / `CreateCard.h`); CSVs are the official human/agent-facing catalog from the Data page.
- JP is optional if you work in English only.

**How it is used**

- Look up IDs when editing `deck.csv`.
- Cross-check names/effects while designing heuristics.
- Note: one logical card can span multiple CSV rows (one row per attack/move). Example: Kyogre `721` has two attack rows.

---

## Card ID PDFs

### `Card_ID List_EN.pdf` / `Card_ID List_JP.pdf`

| Attribute | Value |
|-----------|--------|
| Size | ~138 MB (EN), ~182 MB (JP) |
| Role | Human visual reference for card IDs |

**Required?** Optional. Not needed at runtime. Safe to exclude from git / working copies if disk-constrained; keep CSVs.

---

## `ptcg_engine/` — official C++ simulator source

```
ptcg_engine/
└── ptcgProgram 22/
    ├── README.md
    ├── REUSE.toml
    ├── LICENSES/
    │   └── LicenseRef-PTCG-ABC-Competition-Use-Only.txt
    ├── game.sln
    ├── game.vcxproj
    ├── game.vcxproj.filters
    ├── Export.cpp          # DLL/shared-lib C ABI exports
    ├── All.h               # InitializeAll()
    └── *.h                 # Header-only game logic
```

### Why it exists

Announced by organizers as `ptcg_engine.zip` on the Data page ([discussion #717141](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/717141)). It is the **cabt Engine** source used to score matches. Intended for local testing, verification, and training — not redistribution.

### Required?

- **Required** if you rebuild `cg.dll` / `libcg.so` yourself or need ground-truth of rules/effects.
- **Not required** to run the prebuilt binaries already shipped inside `sample_submission/.../cg/`.

### Key contents

| File / area | Role |
|-------------|------|
| `Export.cpp` | C API: `GameInitialize`, `BattleStart`, `Select`, `SearchBegin`, … |
| `Api.h` / `ApiData.h` | Battle + agent search session wrappers |
| `BattleData.h` | `init` / `start` / `next` game stepping |
| `State.h` | Full match state, win checks, `step()`, selection validation |
| `GameProc.h` | Turn loop, `MainSelect`, attacks, retreat, end turn |
| `SetupProc.h` | Mulligan, active/bench setup, prizes |
| `SelectProc.h` | Coin flips, prizes, energy/tool selection helpers |
| `CardImpl.h` / `CreateCard.h` / `InitializeCard.h` | Embedded card definitions (~0.9 MB CardImpl) |
| `Effect*.h` / `PullTrigger.h` | Instant/continual effects & triggers |
| `Search.h` | Lookahead search state pool for agents |
| `ToJson.h` / `ApiJson.h` | Observation / visualizer JSON |
| `Core.h` | Constants: `DECK_SIZE=60`, `PRIZE_SIZE=6`, `FIRST_HAND=7`, max 4 copies |
| VS 2022 project | C++20, `v143`, `DynamicLibrary` |

### License

Competition-use-only. Binding terms: [Competition Rules](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/rules). Delete after the competition ends. Do not redistribute.

---

## `sample_submission/` — official sample submission

Nested layout as shipped in the dataset:

```
sample_submission/
└── sample_submission/
    ├── main.py              # Agent entry point (random policy)
    ├── deck.csv             # 60 card IDs (sample Mega Abomasnow / Water deck)
    └── cg/                  # Official Python SDK + native engine binaries
        ├── __init__.py
        ├── api.py           # Observation dataclasses + Search API
        ├── game.py          # battle_start / battle_select / battle_finish
        ├── sim.py           # ctypes loader for platform binary
        ├── utils.py         # dict/JSON → dataclass helpers
        ├── cg.dll           # Windows
        ├── libcg.so         # Linux x86_64
        ├── libcg-arm64.so   # Linux ARM64
        └── libcg.dylib      # macOS
```

### Why it exists

Canonical submission shape and the same native logic as Kaggle evaluation. Official overview: submissions are `.tar.gz` with `main.py` + `deck.csv` at archive top level.

### Required?

**Required** for local development and as the packaging template.

### How each piece is used

| File | Role |
|------|------|
| `main.py` | Defines `agent(obs_dict) -> list[int]`. First call (`select is None`) returns deck; later calls return option indices. |
| `deck.csv` | One card ID per line, exactly 60 lines. Loaded by agent and/or environment. |
| `cg/api.py` | Typed Observation API + `search_begin` / `search_step` for planning. |
| `cg/game.py` | Direct battle control without `kaggle-environments`. |
| `cg/sim.py` | Loads correct shared library; calls `GameInitialize()`. |
| Native libs | Precompiled cabt engine (same family as `ptcg_engine` source). |

**Note:** On Kaggle evaluate, agent files live under `/kaggle_simulations/agent/`. The sample `main.py` already falls back to that path for `deck.csv`.

---

## What is *not* in the dataset zip (but is official)

These are official competition resources that are **not** files inside the Data download. See `MISSING_RESOURCES.md`.

- PTCGABC cabt Engine documentation site
- `kaggle-environments` Python package (`cabt` env + visualizer)
- Official rule-differences discussion post
- Official Pokémon TCG rulebook PDF
- Competition Rules / FAQ / Docker image reference
- Hackathon sister competition (optional)

---

## Quick “is this required?” matrix

| Asset | Before any agent coding | Before submission | Before engine rebuild |
|-------|-------------------------|-------------------|------------------------|
| `sample_submission/.../main.py` + `cg/` binaries | Yes | Yes (template) | No |
| `deck.csv` | Yes | Yes | No |
| `EN_Card_Data.csv` | Strongly recommended | Recommended | No |
| `JP_Card_Data.csv` | No | No | No |
| Card ID PDFs | No | No | No |
| `ptcg_engine` source | No | No | Yes |
| `kaggle-environments` (install) | Recommended | Recommended for local parity | No |
