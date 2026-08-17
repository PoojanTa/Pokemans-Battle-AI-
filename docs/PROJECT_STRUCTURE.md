# Recommended Project Structure

Ideal layout for local development. **Recommendation only — official files have not been moved.**

Preserve competition Data paths until you intentionally reorganize (and keep License/README intact for `ptcg_engine`).

---

## Target layout

```text
pokemon-tcg-ai-battle/
├── docs/                          # This documentation set + official bookmarks
│   ├── DATASET_STRUCTURE.md
│   ├── MISSING_RESOURCES.md
│   ├── PROJECT_STRUCTURE.md
│   ├── ENGINE_ARCHITECTURE.md
│   ├── SAMPLE_AGENT.md
│   ├── SIMULATOR_FLOW.md
│   ├── LOCAL_SETUP.md
│   ├── ROADMAP.md
│   └── official/                  # Bookmarks / downloaded rulebook / notes (optional)
│
├── dataset/                       # Optional: aliases or copies of competition Data
│   ├── cards/
│   │   ├── EN_Card_Data.csv       # ← currently at repo root
│   │   ├── JP_Card_Data.csv
│   │   ├── Card_ID_List_EN.pdf
│   │   └── Card_ID_List_JP.pdf
│   └── README.md                  # “source: Kaggle Data download”
│
├── sdk/                           # Python cabt SDK used by agents
│   └── cg/                        # ← currently sample_submission/.../cg/
│       ├── api.py
│       ├── game.py
│       ├── sim.py
│       ├── utils.py
│       ├── cg.dll
│       ├── libcg.so
│       ├── libcg-arm64.so
│       └── libcg.dylib
│
├── simulator/                     # Optional thin wrappers around cg.game / kaggle env
│   └── run_episode.py             # (to be written later — not official)
│
├── engine/                        # C++ source (official)
│   └── ptcgProgram/               # ← currently ptcg_engine/ptcgProgram 22/
│       ├── Export.cpp
│       ├── *.h
│       ├── game.sln
│       └── LICENSES/
│
├── baseline/                      # Official / env baselines (references only)
│   ├── random/                    # sample_submission main.py policy
│   └── first/                     # kaggle-environments cabt.first_agent
│
├── sample_submission/             # Keep official nesting OR flatten for packaging
│   ├── main.py
│   ├── deck.csv
│   └── cg/ -> ../sdk/cg           # symlink optional
│
├── agents/                        # Your agents (future — empty for now)
│   ├── random/
│   ├── rule_based/
│   ├── heuristic/
│   ├── mcts/
│   └── rl/
│
├── evaluation/                    # Match runners, ladders, metrics (future)
├── experiments/                   # Hyperparams / run configs (future)
├── logs/                          # Episode logs
├── replays/                       # HTML / visualize_data dumps
├── submission/                    # Built .tar.gz artifacts (gitignored)
│
├── scripts/                       # Setup, package, smoke tests (future)
├── tests/                         # Unit tests against cg (future)
├── configs/                       # Deck lists, eval settings (future)
│
├── requirements.txt               # kaggle-environments, etc. (future)
└── README.md                      # Project entry (future)
```

---

## Mapping: current workspace → recommended

| Current path | Recommended path | Action |
|--------------|------------------|--------|
| `EN_Card_Data.csv` | `dataset/cards/EN_Card_Data.csv` | Move later |
| `JP_Card_Data.csv` | `dataset/cards/JP_Card_Data.csv` | Move later |
| `Card_ID List_*.pdf` | `dataset/cards/` | Move later (or keep external) |
| `ptcg_engine/ptcgProgram 22/` | `engine/ptcgProgram/` | Move later; keep LICENSE/README |
| `sample_submission/sample_submission/` | `sample_submission/` (flatten one nest) | Flatten later for packaging clarity |
| `sample_submission/.../cg/` | `sdk/cg/` | Copy/symlink later |
| *(missing)* docs | `docs/` | **Created** |

---

## Packaging note (do not invent)

Submission archive must contain at **top level**:

- `main.py`
- `deck.csv`
- typically `cg/` (if you import from `cg`)

Build from a flat staging folder (see `LOCAL_SETUP.md`):

```bash
tar -czvf submission.tar.gz *
```

Keep `submission/` gitignored. Max size **197.7 MiB**.

---

## What not to put in the repo

- Redistributed `ptcg_engine` outside competition use
- Large trained weights beyond submission needs (watch size limit)
- Secrets / Kaggle API keys
- Unofficial third-party engines

---

## Minimal working tree (if you postpone reorganization)

You can develop **without** moving anything:

```text
./sample_submission/sample_submission/   # run & package from here
./EN_Card_Data.csv
./ptcg_engine/
./docs/                                  # understanding (this set)
```
