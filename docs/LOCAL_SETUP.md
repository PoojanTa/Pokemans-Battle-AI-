# Local Setup Guide

Reproducible local environment using **only official** competition resources.

Workspace already contains the Data download. This guide installs what is missing (`kaggle-environments`, Python deps) and shows how to run / package.

---

## Prerequisites

| Item | Requirement |
|------|-------------|
| OS | Windows / Linux / macOS (binaries for all three ship in `sample_submission/.../cg/`) |
| Python | **3.11+** recommended (`kaggle-environments` current metadata: `requires-python >= 3.11`). This machine detected **3.11.5**. |
| Compiler (optional) | Visual Studio 2022 (v17.12 / toolset v143) only if rebuilding engine from `ptcg_engine` |
| Disk | Card PDFs are large (~320 MB combined); CSVs + engine + sample are enough to develop |

---

## 1. Virtual environment

From the repo root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

---

## 2. Dependencies

### Required for local episodes (official)

```bash
pip install kaggle-environments
```

Competition Overview cites **kaggle-environments 1.14.10** as the documented cabt config snapshot. Prefer a version that still includes `cabt`; if PyPI visualizer assets are missing, install from GitHub:

```bash
pip install "git+https://github.com/Kaggle/kaggle-environments.git"
```

### Standard library only for the sample agent

The official sample (`main.py` + `cg/`) needs **no extra pip packages** beyond a working Python — it loads the native library via `ctypes`.

### Optional

| Package | Why |
|---------|-----|
| `ipython` / Jupyter | Interactive debugging |
| Docker | Parity with [official Dockerfile](https://github.com/Kaggle/kaggle-environments/blob/master/docker/Dockerfile) / `gcr.io/kaggle-images/python:v163` |

There is **no** separate official `requirements.txt` inside the Data zip.

---

## 3. Locate the official SDK

```text
sample_submission/sample_submission/
  main.py
  deck.csv
  cg/   ← must stay importable as package "cg"
```

Working directory for smoke tests should be that folder (so `import cg` and `deck.csv` resolve).

On Kaggle evaluate, files are under `/kaggle_simulations/agent/` — the sample already handles that for `deck.csv`.

---

## 4. Verify native library loads

```powershell
cd "sample_submission\sample_submission"
python -c "from cg.api import all_card_data; print(len(all_card_data()))"
```

Expect a positive card count (engine-embedded table). If load fails, check that the OS-matching binary exists (`cg.dll` on Windows).

---

## 5. Run a local game (official Getting Started pattern)

Create a tiny runner **outside** official files if needed, or run from a notebook. Official pattern from https://matsuoinstitute.github.io/cabt/:

```python
from kaggle_environments import make
from main import agent

with open("deck.csv") as f:
    deck = [int(line) for line in f.readlines() if line.strip()]

env = make("cabt")
# Optional: configuration={"decks": [deck, deck]} appears in docs;
# default cabt flow still collects decks from the first agent returns.
env.run([agent, agent])

with open("result.html", "w", encoding="utf-8") as f:
    f.write(env.render(mode="html"))
print("done", env.steps[-1][0].reward, env.steps[-1][1].reward)
```

Run with cwd = `sample_submission/sample_submission`.

### Against official env baselines

```python
env.run([agent, "random"])
env.run([agent, "first"])
```

(`"random"` / `"first"` are defined in official `cabt.py`.)

### Direct Game API (no kaggle-environments)

```python
from cg.game import battle_start, battle_select, battle_finish
from main import agent, read_deck_csv

deck = read_deck_csv()
obs, start = battle_start(deck, deck)
assert start.errorPlayer < 0

# Single-policy self-play: always answer for whoever yourIndex is
while obs["current"]["result"] < 0:
    # Direct API observations always include select during play
    action = agent(obs)
    obs = battle_select(action)

print("result", obs["current"]["result"])
battle_finish()
```

Note: the sample `agent` returns a deck when `select is None`. In direct mode after `battle_start`, `select` should be present; if you reuse `agent`, ensure you do not hit the deck branch mid-game.

---

## 6. Run the baseline

| Baseline | How |
|----------|-----|
| Sample random | `env.run([agent, agent])` with official `main.py` |
| Env random | `env.run(["random", "random"])` |
| Env first | `env.run(["first", "random"])` |

No separate “baseline package” beyond these official agents.

---

## 7. Debug

| Technique | How |
|-----------|-----|
| Print observation | `print(obs["select"]["context"], obs["select"]["option"][:5])` |
| Typed view | `to_observation_class(obs)` |
| Board dump | `from cg.game import visualize_data; print(visualize_data())` after a battle step |
| HTML replay | `env.render(mode="html")` — if blank renderer, install kaggle-environments from GitHub (known PyPI visualizer packaging gap) |
| Engine logs | Use `Observation.logs` / `LogType` |
| Illegal action | Catch `IndexError` / env `INVALID`; check min/max counts |
| Deck errors | `StartData.errorType`: 1 invalid ID, 2 copy limit, 3 no Basic, 4 ACE SPEC |
| Rules vs sim | Read https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/708586 |
| Native rebuild | Open `ptcg_engine/ptcgProgram 22/game.sln` in VS 2022; replace `cg.dll` carefully |

---

## 8. Package a submission

Official instructions (Overview):

1. Stage a **flat** directory:

```text
staging/
  main.py
  deck.csv
  cg/
    api.py
    game.py
    sim.py
    utils.py
    __init__.py
    cg.dll
    libcg.so
    libcg-arm64.so
    libcg.dylib
```

2. From `staging/`:

```bash
tar -czvf submission.tar.gz *
```

On Windows (PowerShell), use tar (Windows 10+) or WSL:

```powershell
tar -czvf submission.tar.gz *
```

3. Upload under **My Submissions**. Validation self-play runs first.

### Constraints (FAQ)

| Limit | Value |
|-------|--------|
| Archive size | ≤ **197.7 MiB** |
| Daily submits | 5 |
| Active on ladder | Latest **2** |
| Runtime path | `/kaggle_simulations/agent/` |
| HDD / RAM / vCPU | 11.8 GiB / 12.2 GiB / 2 |

Ensure imports work from that path (relative imports / `cg` next to `main.py`).

---

## 9. Optional Docker parity

```bash
docker pull gcr.io/kaggle-images/python:v163
# or build from kaggle-environments/docker/Dockerfile
```

Mount your staging agent directory and run the same `kaggle_environments` script inside the container.

---

## 10. Read order (official docs)

1. https://matsuoinstitute.github.io/cabt/
2. https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/708586
3. https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/rules
4. `docs/ENGINE_ARCHITECTURE.md` + `docs/SIMULATOR_FLOW.md` (this repo)

---

## 11. Kaggle API auth & GPU

Auth for the `kaggle` CLI uses your user token file (not committed):

```text
C:\Users\<YOU>\.kaggle\access_token
```

Modern tokens look like `KGAT_…`. Legacy `kaggle.json` is optional. Install CLI in the project venv:

```powershell
.\.venv\Scripts\Activate.ps1
pip install kaggle
kaggle competitions files pokemon-tcg-ai-battle
```

**GPU vs CPU for this competition**

| Environment | Role |
|-------------|------|
| Local | CPU (or your own GPU) for debug / self-play |
| Kaggle Notebook | Use **GPU** for heavy training when needed |
| Submission evaluation | **CPU only** — 2 vCPU / 12.2 GiB RAM (Overview) |

Full steps (auth options, kernel push, training workflow): **`docs/KAGGLE_GPU.md`**. Never commit `.env`, `access_token`, or `kaggle.json` (see `.gitignore`).

---

## Smoke-check checklist

- [ ] venv active, Python ≥ 3.11
- [ ] `pip show kaggle-environments`
- [ ] `pip show kaggle` and `kaggle competitions files pokemon-tcg-ai-battle` succeeds
- [ ] `from cg.api import all_card_data` works in sample folder
- [ ] Self-play episode completes without `INVALID`
- [ ] `submission.tar.gz` has top-level `main.py` + `deck.csv`
- [ ] Archive &lt; 197.7 MiB
