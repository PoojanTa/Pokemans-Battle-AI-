"""One-shot splitter: v7 monolith -> agents/v8 modular layout."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V8 = ROOT / "agents" / "v8"
SRC = (V8 / "_v7_source.py").read_text(encoding="utf-8")
LINES = SRC.splitlines(keepends=True)


def find(prefix: str) -> int:
    for i, line in enumerate(LINES):
        if line.startswith(prefix):
            return i
    raise SystemExit(f"marker not found: {prefix!r}")


# Section boundaries (0-indexed)
i_det = find("# ------------------------------------------------------- determinization / fill")
i_search = find("# ------------------------------------------------------------------- search")
i_ismcts = find("# ------------------------------------------------------------------- ISMCTS")
i_entry = find("# ---------------------------------------------------------------- entry point")

header_imports = '''\
"""Shared heuristics / world-model helpers for today-v1 (forked from agents/v7)."""
from __future__ import annotations

import math
import os
import random
import re
import time
import unicodedata
from collections import Counter
from functools import lru_cache
from typing import Iterable

from cg.api import (
    AreaType,
    CardData,
    EnergyType,
    Observation,
    Option,
    OptionType,
    SelectContext,
    SelectData,
    SelectType,
    State,
    all_attack,
    all_card_data,
    search_begin,
    search_end,
    search_release,
    search_step,
    to_observation_class,
)

'''

# heuristics = everything before determinization, but keep imports clean.
# Drop original module docstring + imports (lines before search knobs after imports).
# Find start of search knobs comment after imports.
i_knobs = find("# ---------------------------------------------------------------- search knobs")
heuristics_body = "".join(LINES[i_knobs:i_det])
# Also include expectimax / candidate_actions from search section (before ISMCTS)
# but NOT _fill_hidden (that goes to belief).
search_mid = "".join(LINES[i_search:i_ismcts])

heuristics_py = (
    header_imports
    + heuristics_body
    + "\n# ------------------------------------------------------------------- search helpers\n\n"
    + search_mid
)

# belief.py — fill_hidden + templates
belief_py = '''\
"""Opponent belief templates + hidden-info determinization (today-v1).

Injects archetype templates (Grimm/Tusk/Water Mega + optional CSV folder) into
opponent hidden-card sampling, following the Rising Tide notebook pattern
(`_match_archetype` / `_sample_hidden`) while preserving v7\'s own-deck fill
fixes (pad with our energy, no Grass dilution).
"""
from __future__ import annotations

import os
import random
from collections import Counter
from functools import lru_cache
from typing import Iterable

from cg.api import Observation, State, all_card_data

from heuristics import (
    _card,
    _dominant_energy,
    _fallback_basic_id,
    _fallback_energy_id,
    _flag,
    _is_basic_energy,
    _me,
    _opp,
    _our_energy_id,
    _visible_card_ids,
)

# Hard-coded public archetypes from the Rising Tide notebook (+ our ship deck).
_GRIMM_IDS = [
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 104, 104, 112, 112, 112, 112, 646, 646, 646, 646,
    647, 647, 647, 648, 648, 648, 860, 860, 1079, 1079, 1079, 1080, 1086, 1086,
    1086, 1086, 1097, 1097, 1097, 1122, 1137, 1152, 1152, 1152, 1152, 1182, 1182,
    1219, 1219, 1219, 1219, 1227, 1227, 1227, 1227, 1231, 1259, 1259, 1259, 1259,
]
_TUSK_IDS = [
    58, 58, 58, 58, 344, 344, 344, 344, 345, 345, 1142, 1142, 1142, 1142, 1152,
    1152, 1152, 1152, 1086, 1086, 1086, 1086, 1122, 1122, 1122, 1122, 1121, 1123,
    1123, 1123, 1123, 1197, 1197, 1197, 1197, 1185, 1185, 1185, 1185, 1182, 1182,
    1182, 1182, 1204, 1204, 1194, 1194, 1247, 1147, 20, 20, 20, 20, 11, 11, 11, 11,
    345, 345, 607,
]

_BASIC_ENERGY = {i: i for i in range(1, 9)}


@lru_cache(maxsize=1)
def _card_table() -> dict[int, object]:
    return {c.cardId: c for c in all_card_data()}


def _pokemon_ids(counter: Counter) -> set[int]:
    table = _card_table()
    out: set[int] = set()
    for cid in counter:
        c = table.get(cid)
        if c is not None and int(c.cardType) == 0:
            out.add(cid)
    return out


def _template_dirs() -> list[str]:
    dirs = [
        "templates",
        "/kaggle_simulations/agent/templates",
        "top20_decks",
        "/kaggle_simulations/agent/top20_decks",
    ]
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        dirs.insert(0, os.path.join(here, "templates"))
    except NameError:
        pass
    return dirs


def _load_templates() -> list[tuple[str, set[int], Counter, list[int]]]:
    """Return (name, pokemon_sig, counts, ids60) for each template."""
    loaded: list[tuple[str, Counter, list[int]]] = []
    # Always include notebook public archetypes.
    loaded.append(("grimmsnarl_public", Counter(_GRIMM_IDS), list(_GRIMM_IDS)))
    loaded.append(("great_tusk_public", Counter(_TUSK_IDS), list(_TUSK_IDS)))

    for d in _template_dirs():
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".csv"):
                continue
            try:
                with open(os.path.join(d, fn), "r", encoding="utf-8") as f:
                    ids = [int(x) for x in f.read().split() if x.strip()][:60]
                if len(ids) == 60:
                    loaded.append((fn, Counter(ids), ids))
            except Exception:
                continue
        break

    out: list[tuple[str, set[int], Counter, list[int]]] = []
    for name, cnt, ids in loaded:
        out.append((name, _pokemon_ids(cnt), cnt, ids))
    return out


_TEMPLATE_SIG: list[tuple[str, set[int], Counter, list[int]]] | None = None


def _templates() -> list[tuple[str, set[int], Counter, list[int]]]:
    global _TEMPLATE_SIG
    if _TEMPLATE_SIG is None:
        _TEMPLATE_SIG = _load_templates()
    return _TEMPLATE_SIG


def match_archetype(op_seen: Counter) -> tuple[Counter, list[int]] | None:
    """Best template by Pokemon-id overlap; None if no Pokemon seen yet."""
    table = _card_table()
    op_mons = {
        cid
        for cid in op_seen
        if (c := table.get(cid)) is not None and int(c.cardType) == 0
    }
    sigs = _templates()
    if not op_mons or not sigs:
        return None
    best: tuple[Counter, list[int]] | None = None
    best_n = 0
    for _name, sig, cnt, ids in sigs:
        n = len(sig & op_mons)
        if n > best_n:
            best, best_n = (cnt, ids), n
    return best if best_n >= 1 else None


def opponent_prior(state: State, seen: Counter | None = None) -> list[int]:
    """60-card opponent list: template match if possible, else observation prior."""
    if seen is None:
        seen = Counter(_visible_card_ids(state, 1 - state.yourIndex))

    tpl = match_archetype(seen)
    if tpl is not None:
        cnt, ids = tpl
        # Start from the full template list, then we subtract seen in fill_hidden.
        return list(ids)

    pool: list[int] = []
    for cid, n in seen.items():
        c = _card(cid)
        if c is None:
            continue
        cap = 60 if int(c.cardType) == 5 else 4
        pool.extend([cid] * min(cap, max(n, n + 1)))
    basic = _fallback_basic_id()
    energy = _dominant_energy(seen.elements()) or _our_energy_id()
    i = 0
    while len(pool) < 60:
        pool.append(energy if (i % 3) else basic)
        i += 1
    return pool[:60]


def fill_hidden(
    obs: Observation,
    decklist: list[int],
    rng: random.Random,
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int]]:
    """Stochastic hidden-info fill; opponent side uses belief templates."""
    state = obs.current
    assert state is not None
    me = _me(state)
    opp = _opp(state)

    rem = Counter(decklist)
    for cid in _visible_card_ids(state, state.yourIndex):
        if rem[cid] > 0:
            rem[cid] -= 1
    my_pool: list[int] = []
    for cid, n in rem.items():
        my_pool.extend([cid] * n)
    fill_fix = _flag("CABT_V7_FILL")
    energy = _our_energy_id() if fill_fix else _fallback_energy_id()
    my_need = me.deckCount + (len(me.prize) if me.prize else 0) if fill_fix else 80
    while len(my_pool) < my_need:
        my_pool.append(energy)
    rng.shuffle(my_pool)

    opp_seen = Counter(_visible_card_ids(state, 1 - state.yourIndex))
    opp_pool = opponent_prior(state, opp_seen)
    opp_rem = Counter(opp_pool)
    for cid, n in opp_seen.items():
        take_n = min(n, opp_rem[cid])
        opp_rem[cid] -= take_n
    opp_list: list[int] = []
    for cid, n in opp_rem.items():
        opp_list.extend([cid] * n)
    basic = _fallback_basic_id()
    if fill_fix:
        opp_energy = _dominant_energy(opp_seen.elements()) or _our_energy_id()
    else:
        opp_energy = energy
    # If template matched but still short after subtracting seen, pad from template
    # remainder / energy rather than pure Grass.
    opp_need = (
        opp.deckCount + (len(opp.prize) if opp.prize else 0) + opp.handCount + 2
        if fill_fix
        else 80
    )
    while len(opp_list) < opp_need:
        opp_list.append(opp_energy if len(opp_list) % 3 else basic)
    rng.shuffle(opp_list)

    def take(pool: list[int], n: int, prefer_basic: bool = False) -> list[int]:
        out: list[int] = []
        if n <= 0:
            return out
        if prefer_basic:
            for i, cid in enumerate(pool):
                c = _card(cid)
                if c is not None and c.basic and int(c.cardType) == 0:
                    out.append(pool.pop(i))
                    break
            if not out:
                out.append(basic)
        while len(out) < n:
            out.append(pool.pop() if pool else energy)
        return out

    your_prize: list[int] = []
    if me.prize:
        for c in me.prize:
            your_prize.append(c.id if c is not None else take(my_pool, 1)[0])
    your_deck = take(my_pool, me.deckCount)

    opp_prize: list[int] = []
    if opp.prize:
        for c in opp.prize:
            opp_prize.append(c.id if c is not None else take(opp_list, 1)[0])

    opp_deck = take(opp_list, opp.deckCount, prefer_basic=(state.turn <= 0))
    if state.turn <= 0 and not any(
        (_card(c) is not None and _card(c).basic and int(_card(c).cardType) == 0) for c in opp_deck
    ):
        if opp_deck:
            opp_deck[0] = basic
        else:
            opp_deck = [basic]

    opp_hand = take(opp_list, opp.handCount)
    if state.turn <= 0 and opp.handCount > 0:
        if not any(
            (_card(c) is not None and _card(c).basic and int(_card(c).cardType) == 0)
            for c in opp_hand + opp_deck
        ):
            opp_hand[0] = basic

    opp_active: list[int] = []
    if opp.active and len(opp.active) > 0 and opp.active[0] is None:
        opp_active = [basic]

    return your_deck, your_prize, opp_deck, opp_prize, opp_hand, opp_active


# Back-compat aliases used by search_ismcts
_fill_hidden = fill_hidden
_opponent_prior = opponent_prior
_match_archetype = match_archetype
'''

# Extract ISMCTS section and rewrite imports + fill_hidden source
ismcts_body = "".join(LINES[i_ismcts:i_entry])
# Replace _fill_hidden( with belief fill — already named _fill_hidden in belief
# Replace _action_prior calls to go through rl_prior.action_prior

search_ismcts_py = '''\
"""Adaptive ISMCTS decision procedure (forked from agents/v7)."""
from __future__ import annotations

import math
import os
import random
import time

from cg.api import (
    Observation,
    SelectContext,
    SelectData,
    SelectType,
    State,
    search_begin,
    search_end,
    search_release,
    search_step,
)

from belief import fill_hidden
from heuristics import (
    _ISMCTS_BRANCH,
    _ISMCTS_C_PUCT,
    _ISMCTS_LOG_ENV,
    _ISMCTS_MIN_SIMS,
    _ISMCTS_ROLLOUT_ENV,
    _ISMCTS_ROLLOUT_PLIES,
    _ISMCTS_SIM_CAP,
    _PROBE_BUDGET_FRAC,
    _PROBE_MIN_BUDGET_S,
    _SEARCH_BRANCH,
    _SEARCH_MAX_OPTIONS,
    _attack_damage_table,
    _board_features,
    _candidate_actions,
    _expectimax_choose,
    _indices_of,
    _score_main_option,
    choose_action,
    evaluate_state,
)
from rl_prior import action_prior as _action_prior

# Re-bind name used inside extracted body
_fill_hidden = fill_hidden

''' + ismcts_body

# Fix: ismcts_body still has `from` nothing but uses OptionType - need OptionType import
# Check what's used in ISMCTS section
search_ismcts_py = search_ismcts_py.replace(
    "from cg.api import (\n    Observation,\n    SelectContext,\n    SelectData,\n    SelectType,\n    State,\n",
    "from cg.api import (\n    Observation,\n    OptionType,\n    SelectContext,\n    SelectData,\n    SelectType,\n    State,\n",
)

rl_prior_py = '''\
"""Optional tiny RL policy prior over legal actions (today-v1 stub).

Fail-safe: if weights are missing or scoring fails, falls back to the v7
heuristic `_action_prior` (sigmoid of `_score_main_option`).

To plug real weights later
--------------------------
1. Train a small policy that maps a fixed feature vector + action index to a
   logit (or probability). Recommended: collect self-play tuples
   (obs_features, legal_mask, chosen_action) with `experiments/gen_selfplay.py`.
2. Export weights as a flat list / numpy-free JSON, e.g. `policy_weights.json`
   next to `main.py` (no pickle — Kaggle-friendly).
3. Implement `load_weights()` below to read that file and set `_WEIGHTS`.
4. Implement `score_action(...)` to compute a logit from features; keep the
   try/except so any failure returns `None` and the heuristic prior is used.

This stub intentionally does **not** depend on torch/numpy at import time.
"""
from __future__ import annotations

import json
import math
import os
import random
from typing import Any

from cg.api import SelectContext, SelectData, SelectType, State

# Lazily populated; None means "use heuristic only".
_WEIGHTS: dict[str, Any] | None = None
_LOAD_ATTEMPTED = False


def _weight_candidates() -> list[str]:
    paths = [
        "policy_weights.json",
        "/kaggle_simulations/agent/policy_weights.json",
    ]
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        paths.insert(1, os.path.join(here, "policy_weights.json"))
    except NameError:
        pass
    return paths


def load_weights() -> dict[str, Any] | None:
    """Load optional tiny weights; return None if absent/invalid."""
    global _WEIGHTS, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _WEIGHTS
    _LOAD_ATTEMPTED = True
    for path in _weight_candidates():
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and data.get("version"):
                _WEIGHTS = data
                return _WEIGHTS
        except Exception:
            continue
    _WEIGHTS = None
    return None


def _heuristic_prior(
    select: SelectData,
    state: State | None,
    action: list[int],
    rng: random.Random,
    damage_override: dict[int, int] | None = None,
) -> float:
    """v7 heuristic prior in (0, 1]. Imported lazily to avoid cycles at import."""
    from heuristics import _board_features, _score_main_option, choose_action

    if state is None or not action:
        return 0.05
    opts = select.option
    if select.type == SelectType.MAIN or select.context == SelectContext.MAIN:
        feat = _board_features(state)
        i = action[0]
        if 0 <= i < len(opts):
            raw = _score_main_option(i, opts[i], state, feat, damage_override)
            return 0.05 + 0.95 / (1.0 + math.exp(-raw / 40.0))
    heur = choose_action(select, state, rng)
    if action == heur:
        return 1.0
    return max(0.05, 0.6 - 0.05 * action[0])


def score_action(
    select: SelectData,
    state: State | None,
    action: list[int],
    weights: dict[str, Any],
) -> float | None:
    """Return a prior in (0, 1] from weights, or None to fall back.

    Stub: supports a trivial bias table `{"bias": {str(action_index): float}}`
    if present; otherwise returns None.
    """
    if state is None or not action or select is None:
        return None
    bias = weights.get("bias")
    if not isinstance(bias, dict):
        return None
    try:
        key = str(action[0]) if len(action) == 1 else ",".join(str(x) for x in action)
        if key not in bias:
            return None
        raw = float(bias[key])
        return 0.05 + 0.95 / (1.0 + math.exp(-raw))
    except Exception:
        return None


def action_prior(
    select: SelectData,
    state: State | None,
    action: list[int],
    rng: random.Random,
    damage_override: dict[int, int] | None = None,
) -> float:
    """PUCT prior: RL stub if available, else heuristic."""
    try:
        w = load_weights()
        if w is not None:
            scored = score_action(select, state, action, w)
            if scored is not None:
                return float(scored)
    except Exception:
        pass
    return _heuristic_prior(select, state, action, rng, damage_override)
'''

main_py = '''\
"""today-v1 / v8 cabt agent entry (belief templates + adaptive ISMCTS + RL stub).

Kaggle loads this file via exec() with no `__file__`. Sibling modules
(`heuristics`, `belief`, `search_ismcts`, `rl_prior`) must sit next to main.py
in the submission archive (see scripts/package_submission.py).
"""
from __future__ import annotations

from cg.api import search_end, to_observation_class

from heuristics import (
    _EMERGENCY_DECK,
    _rng,
    _time_budget,
    choose_action,
    read_deck_csv,
    _profile_deck,
)
from search_ismcts import search_choose

_OUR_DECK: list[int] | None = None


def agent(obs_dict: dict) -> list[int]:
    global _OUR_DECK
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        _OUR_DECK = read_deck_csv()
        _profile_deck(_OUR_DECK)
        return _OUR_DECK

    if _OUR_DECK is None:
        try:
            _OUR_DECK = read_deck_csv()
        except Exception:
            _OUR_DECK = list(_EMERGENCY_DECK)
        _profile_deck(_OUR_DECK)

    try:
        choice = search_choose(obs, _OUR_DECK, _rng, _time_budget(obs_dict))
        if choice is not None:
            return choice
    except Exception:
        try:
            search_end()
        except Exception:
            pass

    try:
        return choose_action(obs.select, obs.current, _rng)
    except Exception:
        sel = obs.select
        n = len(sel.option)
        k = max(sel.minCount, min(sel.maxCount, 1))
        return list(range(min(k, n)))
'''

# Write files
(V8 / "heuristics.py").write_text(heuristics_py, encoding="utf-8", newline="\n")
(V8 / "belief.py").write_text(belief_py, encoding="utf-8", newline="\n")
(V8 / "rl_prior.py").write_text(rl_prior_py, encoding="utf-8", newline="\n")
(V8 / "search_ismcts.py").write_text(search_ismcts_py, encoding="utf-8", newline="\n")
(V8 / "main.py").write_text(main_py, encoding="utf-8", newline="\n")

print("wrote modular v8")
for name in ["main.py", "heuristics.py", "belief.py", "search_ismcts.py", "rl_prior.py", "deck.csv"]:
    p = V8 / name
    print(f"  {name}: {p.stat().st_size} bytes")
