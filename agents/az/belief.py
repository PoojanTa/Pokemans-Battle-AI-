"""Bounded opponent belief + hidden-info determinization (today-v1).

Injects archetype templates (Grimm/Tusk/Water Mega + optional CSV folder) into
opponent hidden-card sampling, following the Rising Tide notebook pattern
(`_match_archetype` / `_sample_hidden`) while preserving v7's own-deck fill
fixes (pad with our energy, no Grass dilution).

Belief templates are **off by default** (`CABT_BELIEF=0`). The bounded
observation model is enabled by default and can be disabled with
`CABT_OBS_MODEL=0`; it never projects a full archetype from one id.
"""
from __future__ import annotations

import os
import random
from collections import Counter
from functools import lru_cache
from typing import Iterable

from cg.api import Observation, State, all_card_data

import heuristics as H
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

# Default OFF until gated; set CABT_BELIEF=1 to enable template matching.
_BELIEF_ENV = "CABT_BELIEF"
_BELIEF_MIN_OVERLAP_ENV = "CABT_BELIEF_MIN_OVERLAP"
_BELIEF_ALLOW_OWN_ENV = "CABT_BELIEF_ALLOW_OWN"
_OBS_MODEL_ENV = "CABT_OBS_MODEL"
_DEFAULT_MIN_OVERLAP = 2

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


def _belief_enabled() -> bool:
    return _flag(_BELIEF_ENV, default=False)


def _observation_model_enabled() -> bool:
    """Enable the bounded model; set CABT_OBS_MODEL=0 to disable it."""
    return _flag(_OBS_MODEL_ENV, default=True)


def _min_overlap() -> int:
    raw = os.environ.get(_BELIEF_MIN_OVERLAP_ENV)
    if raw is None or raw.strip() == "":
        return _DEFAULT_MIN_OVERLAP
    try:
        return max(1, int(raw))
    except ValueError:
        return _DEFAULT_MIN_OVERLAP


def _own_pokemon_sig() -> set[int]:
    """Pokemon ids in our ship deck — skip identical templates (self-poison)."""
    deck = H._OUR_DECK
    if not deck:
        return set()
    return _pokemon_ids(Counter(deck))


def match_archetype(op_seen: Counter) -> tuple[Counter, list[int]] | None:
    """Best template by Pokemon-id overlap; None if disabled / weak match."""
    if not _belief_enabled():
        return None
    table = _card_table()
    op_mons = {
        cid
        for cid in op_seen
        if (c := table.get(cid)) is not None and int(c.cardType) == 0
    }
    sigs = _templates()
    if not op_mons or not sigs:
        return None
    own = _own_pokemon_sig()
    allow_own = _flag(_BELIEF_ALLOW_OWN_ENV, default=False)
    need = _min_overlap()
    best: tuple[Counter, list[int]] | None = None
    best_n = 0
    for _name, sig, cnt, ids in sigs:
        # Do not project our own ship list onto the opponent (water_mega.csv)
        # unless explicitly allowed for ablations.
        if own and sig == own and not allow_own:
            continue
        n = len(sig & op_mons)
        if n > best_n:
            best, best_n = (cnt, ids), n
    return best if best_n >= need else None


def _observation_prior(seen: Counter) -> list[int]:
    """Build a bounded card-local prior from public observations."""
    pool: list[int] = []
    for cid, n in seen.items():
        c = _card(cid)
        if c is None:
            continue
        cap = 60 if int(c.cardType) == 5 else 4
        if _observation_model_enabled():
            # One observation gets one plausible hidden copy; repeated
            # evidence can support more, never beyond the copy limit.
            target = n + min(max(1, n), max(0, cap - n))
        else:
            target = n + 1
        pool.extend([cid] * min(cap, max(n, target)))
    basic = _fallback_basic_id()
    observed_basics = [
        cid for cid in seen
        if (c := _card(cid)) is not None and c.basic and int(c.cardType) == 0
    ]
    if _observation_model_enabled() and observed_basics:
        # Use observed basic evidence before inventing a generic basic.
        basic = max(observed_basics, key=lambda cid: seen[cid])
    energy = _dominant_energy(seen.elements()) or _our_energy_id()
    i = 0
    while len(pool) < 60:
        pool.append(energy if (i % 3) else basic)
        i += 1
    return pool[:60]


def opponent_prior(state: State, seen: Counter | None = None) -> list[int]:
    """60-card opponent list: optional template match, else observation prior."""
    if seen is None:
        seen = Counter(_visible_card_ids(state, 1 - state.yourIndex))

    tpl = match_archetype(seen)
    if tpl is not None:
        _cnt, ids = tpl
        # Start from the full template list, then we subtract seen in fill_hidden.
        return list(ids)

    return _observation_prior(seen)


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
