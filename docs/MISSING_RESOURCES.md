# Missing Official Resources

Resources that are **official** for the [PTCG AI Battle Challenge Simulation](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle) but are **not present as files in this workspace dataset**.

Only official organizer / Kaggle / Pokémon Company / Matsuo Institute sources are listed. Third-party blogs and unofficial forks are excluded.

---

## Summary

| # | Resource | Priority | Required before development? | Present in workspace? |
|---|----------|----------|-------------------------------|------------------------|
| 1 | cabt Engine API docs | **P0** | Strongly yes (read) | No (web only) |
| 2 | `kaggle-environments` + `cabt` env | **P0** | Yes for local episodes | No (not installed) |
| 3 | Official rule differences (host post) | **P0** | Yes (read) | No |
| 4 | Competition Rules | **P0** | Yes (accept & read) | No |
| 5 | Official FAQ (Overview) | **P1** | Recommended | No |
| 6 | Official TCG rulebook (MEG) | **P1** | Recommended | No |
| 7 | Kaggle Environments Docker / Dockerfile | **P1** | Optional (parity) | No |
| 8 | cabt HTML visualizer assets | **P1** | Optional (replays) | No |
| 9 | Organizer discussion: engine release notes | **P1** | Recommended | No |
| 10 | Competition Discussion forum (ongoing) | **P2** | Ongoing | No |
| 11 | Sister Hackathon competition | **P3** | No (Simulation-only ok) | No |
| 12 | Official starter notebook | **P2** | Optional | None identified as host-authored notebook in Data zip |

---

## 1. PTCGABC cabt Engine Documentation

**Name:** PTCGABC cabt Engine Documentation (v0.1.0)

**Official URL:** https://matsuoinstitute.github.io/cabt/

**Related pages:**

- https://matsuoinstitute.github.io/cabt/api.html
- https://matsuoinstitute.github.io/cabt/game.html
- https://matsuoinstitute.github.io/cabt/sim.html
- https://matsuoinstitute.github.io/cabt/utils.html

**Purpose:** Official Python API reference for Observation structures, Game API (`battle_*`), Search API (`search_*`), and Getting Started example using `kaggle_environments.make("cabt", ...)`.

**Why needed:** Canonical explanation of observations, legal actions, and local battle scripts. Linked from the competition Overview as “Simulator API Documentation”.

**Priority:** P0

**Download instructions:** Browse / bookmark; optionally mirror HTML locally for offline reading (do not scrape card IP beyond fair use for competition).

**Expected folder location:** `docs/official/cabt/` (bookmarks or offline mirror only)

**Required before development:** Yes — read Getting Started + Observation structure before writing agents.

---

## 2. `kaggle-environments` (cabt integration)

**Name:** Kaggle Environments — `cabt` environment

**Official URL:** https://github.com/Kaggle/kaggle-environments

**cabt tree:** https://github.com/Kaggle/kaggle-environments/tree/master/kaggle_environments/envs/cabt

**Key files:**

- `cabt.py` — interpreter, built-in `random` / `first` baseline agents, HTML renderer hook
- `cabt.json` — env spec (`actTimeout`, `runTimeout`, rewards)
- `cg/` — native libs + thinner Python bindings (battle path; Search API bindings may be thinner than sample_submission)
- `visualizer/` — official replay UI source

**Purpose:** Same evaluation harness used on Kaggle. `env = make("cabt"); env.run([agent, agent])`.

**Why needed:** Local episode parity, HTML replay, built-in baseline agents (`"random"`, `"first"`).

**Priority:** P0

**Download / install:**

```bash
pip install kaggle-environments
# or for latest cabt fixes:
pip install git+https://github.com/Kaggle/kaggle-environments.git
```

Competition Overview references configuration as of **kaggle-environments 1.14.10**; prefer current PyPI/GitHub for bugfixes, but validate against competition behavior.

**Expected folder location:** Python site-packages (not copied into repo). Optional vendored reference checkout under `third_party/kaggle-environments/` (git submodule) — do **not** commit Pokémon binaries if license forbids redistribution.

**Required before development:** Yes for standard local evaluation. Direct `cg.game.battle_*` works without it but is lower parity.

**Note:** Sample submission `cg/` already includes full `api.py` (Search). The GitHub `envs/cabt/cg/sim.py` may expose fewer Search bindings — prefer the **Data zip sample_submission** SDK for agent-side search.

---

## 3. Official rule differences (Competition Host)

**Name:** Differences Between the Official Pokémon TCG Rules and the Simulator Behavior

**Official URL:** https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/708586

**Author:** shige (Competition Host)

**Purpose:** Documents known simulator ≠ official TCG divergences (unselectable attacks, Mega Zygarde ex Nullifying Zero ordering, simultaneous KO prize order). States **simulator behavior is authoritative** for this competition.

**Why needed:** Prevents incorrect agent assumptions and illegal-attack debugging rabbit holes.

**Priority:** P0

**Download instructions:** Open on Kaggle (sign-in may be required for full UI); save notes under `docs/official/`.

**Expected folder location:** `docs/official/rule_differences.md` (your notes / quote summary)

**Required before development:** Yes (read once).

---

## 4. Competition Rules

**Name:** Official Competition Rules

**Official URL:** https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/rules

**Purpose:** Binding legal terms for Competition Data, Pokémon Elements, submission licenses, allowed use of `ptcg_engine`.

**Why needed:** License for engine + cards; governs what you may redistribute or reuse after the contest.

**Priority:** P0

**Download instructions:** Accept/read on Kaggle.

**Expected folder location:** External (Kaggle). Do not paste full Rules into the repo.

**Required before development:** Yes.

---

## 5. Official FAQ (Overview)

**Name:** Frequently Asked Questions (competition Overview)

**Official URL:** https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/overview/frequently-asked-questions  
(also section on https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/overview)

**Purpose:** Submission size (197.7 MiB), daily limit 5, latest 2 active, agent path `/kaggle_simulations/agent/`, resource caps (HDD/RAM/vCPU), Docker Image link.

**Why needed:** Packaging and resource constraints for submissions.

**Priority:** P1

**Expected folder location:** Summarized in `LOCAL_SETUP.md` (this repo).

**Required before development:** Recommended before first submit.

---

## 6. Official Pokémon TCG Rulebook

**Name:** Pokémon TCG Rulebook (MEG / current link from Overview)

**Official URL:** https://www.pokemon.com/static-assets/content-assets/cms2/pdf/trading-card-game/rulebook/meg_rulebook_en.pdf

**Also referenced:** Competition Overview “How to Play Pokémon TCG” → Data page + Rules & Resources.

**Purpose:** Official table rules for understanding TCG concepts (setup, prizes, checkup, weakness, etc.).

**Why needed:** Domain knowledge; always subordinate to cabt simulator + discussion #708586.

**Priority:** P1

**Download instructions:** Download PDF from Pokémon Company link above.

**Expected folder location:** `docs/official/meg_rulebook_en.pdf` (optional local copy)

**Required before development:** Recommended, not blocking if you already know TCG.

---

## 7. Official Docker image / Dockerfile

**Name:** Kaggle Environments Docker build

**Official URL:** https://github.com/Kaggle/kaggle-environments/blob/master/docker/Dockerfile

**Base image (default in Dockerfile):** `gcr.io/kaggle-images/python:v163`

**Purpose:** Reproduce evaluation OS/Python stack referenced by the FAQ (“For questions about the environment OS or python env, please see: Docker Image”).

**Why needed:** CI / submission-parity debugging when local OS differs.

**Priority:** P1

**Download instructions:**

```bash
# Build from kaggle-environments checkout, or pull Kaggle Python image:
docker pull gcr.io/kaggle-images/python:v163
```

**Expected folder location:** Not in repo; use Docker locally.

**Required before development:** No.

---

## 8. Official cabt visualizer / replay tools

**Name:** cabt visualizer (inside kaggle-environments)

**Official URL:** https://github.com/Kaggle/kaggle-environments/tree/master/kaggle_environments/envs/cabt/visualizer

**Purpose:** HTML replay via `env.render(mode="html")`. Known packaging issue: PyPI wheels may omit built `visualizer/default/dist/index.html` ([issue #1261](https://github.com/Kaggle/kaggle-environments/issues/1261)).

**Why needed:** Debugging episodes visually.

**Priority:** P1

**Download instructions:** Install from GitHub source or build visualizer assets; or use `visualize_data()` string debug path from `cg.game`.

**Expected folder location:** Comes with `kaggle-environments` install.

**Required before development:** No.

---

## 9. Organizer discussion — engine source release

**Name:** Official game engine (`ptcg_engine.zip`) announcement

**Official URL:** https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/717141

**Purpose:** Host notes on license, intended use (local testing/training), no exploiting bugs, keep License/README intact.

**Why needed:** Clarifies how `ptcg_engine/` may be used (already downloaded here).

**Priority:** P1

**Required before development:** Recommended if using C++ source.

---

## 10. Competition Discussion forum

**Name:** Official Discussion

**Official URL:** https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion?sort=hotness

**Purpose:** Organizer FAQs, clarifications, engine updates. Referenced from `ptcg_engine` README.

**Priority:** P2 (monitor)

**Required before development:** No; monitor for host updates.

---

## 11. Sister Hackathon competition

**Name:** PTCG AI Battle Challenge Strategy (Hackathon)

**Official URL:** https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy

**Purpose:** Separate report/hackathon track with prize eligibility. Simulation track does **not** require Hackathon participation.

**Priority:** P3

**Required before development:** No for Simulation leaderboard work.

---

## 12. Official starter notebooks / sample agents

**What exists officially:**

| Item | Location | Status |
|------|----------|--------|
| Sample submission (random agent) | Data zip → `sample_submission/` | **Present** |
| Built-in env agents `random`, `first` | `kaggle_environments/envs/cabt/cabt.py` | Missing until package install |
| Getting Started script | https://matsuoinstitute.github.io/cabt/ | Web only |
| Host-published Kaggle Notebook | Competition Code tab | **Not confirmed as a single official starter in Data zip** — check [Code](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/code) for host-authored notebooks only |

**Priority:** P2 for browsing Code tab for host posts; sample submission already covers the official agent template.

---

## Already present (do not re-download as “missing”)

| Resource | Workspace path |
|----------|----------------|
| Card CSVs | `EN_Card_Data.csv`, `JP_Card_Data.csv` |
| Card ID PDFs | `Card_ID List_EN.pdf`, `Card_ID List_JP.pdf` |
| Engine source | `ptcg_engine/ptcgProgram 22/` |
| Sample agent + SDK + binaries | `sample_submission/sample_submission/` |

---

## Recommended integration order

1. Read cabt docs + discussion #708586 + Rules.
2. `pip install kaggle-environments` (Python ≥ 3.11 per current package metadata).
3. Run Getting Started battle using `sample_submission` agent + deck.
4. Optionally pull Docker image for parity.
5. Optionally clone `kaggle-environments` for visualizer / `cabt.py` study (read-only).
