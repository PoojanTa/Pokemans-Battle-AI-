"""AlphaZero-style RL prior + value for ISMCTS (real weights, not a stub).

Loads `policy_weights.json` next to the agent. When present, PUCT priors come
from the policy head (blended with a light heuristic anchor) and leaf values
can query `net_value()`. If weights are missing/corrupt, falls back to the
v7 heuristic prior / evaluate_state path.

Belief templates stay gated in belief.py (default OFF).
"""
from __future__ import annotations

import math
import os
import random
from typing import Any, Sequence

from cg.api import SelectContext, SelectData, SelectType, State

from encode import encode_action, encode_state
from net import load_net, net_loaded

# Blend: final_prior = (1-α)*heur + α*π_θ  (α high once trained).
_PRIOR_BLEND = float(os.environ.get("CABT_AZ_PRIOR_BLEND", "0.75"))
_VALUE_BLEND = float(os.environ.get("CABT_AZ_VALUE_BLEND", "0.55"))

# Cache last forward for the current select to avoid O(|A|^2) forwards.
_CACHE_KEY: tuple[Any, ...] | None = None
_CACHE_PRIORS: dict[tuple[int, ...], float] = {}
_CACHE_VALUE: float | None = None


def _heuristic_prior(
    select: SelectData,
    state: State | None,
    action: list[int],
    rng: random.Random,
    damage_override: dict[int, int] | None = None,
) -> float:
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


def _select_cache_key(select: SelectData, state: State | None) -> tuple[Any, ...]:
    n = len(select.option) if select and select.option else 0
    st = id(state) if state is not None else 0
    turn = getattr(state, "turn", -1) if state is not None else -1
    return (st, turn, int(select.type) if select else -1, int(select.context) if select else -1, n)


def _ensure_batch(
    select: SelectData,
    state: State | None,
    rng: random.Random,
    damage_override: dict[int, int] | None = None,
) -> None:
    """Run one forward over all singleton legal options; cache priors + value."""
    global _CACHE_KEY, _CACHE_PRIORS, _CACHE_VALUE
    key = _select_cache_key(select, state)
    if key == _CACHE_KEY and _CACHE_PRIORS:
        return
    net = load_net()
    _CACHE_KEY = key
    _CACHE_PRIORS = {}
    _CACHE_VALUE = None
    if net is None or select is None or not select.option:
        return
    try:
        # Only score singleton indices (covers MAIN + most selects). Multi-count
        # selects fall back to heuristic prior per-action below.
        if not (select.maxCount == 1 and select.minCount <= 1):
            svec = encode_state(state)
            _CACHE_VALUE = float(net.value(svec))
            return
        actions = [[i] for i in range(len(select.option))]
        heur_ps = [
            _heuristic_prior(select, state, a, rng, damage_override) for a in actions
        ]
        svec = encode_state(state)
        avecs = [
            encode_action(select, state, a, hp) for a, hp in zip(actions, heur_ps)
        ]
        v, pi = net.evaluate(svec, avecs)
        _CACHE_VALUE = float(v)
        alpha = max(0.0, min(1.0, _PRIOR_BLEND))
        for a, hp, p in zip(actions, heur_ps, pi):
            blended = (1.0 - alpha) * hp + alpha * float(p)
            # Keep PUCT priors in (0, 1]; floor avoids zero-prob starvation.
            _CACHE_PRIORS[tuple(a)] = max(1e-3, blended)
    except Exception:
        _CACHE_PRIORS = {}
        _CACHE_VALUE = None


def action_prior(
    select: SelectData,
    state: State | None,
    action: list[int],
    rng: random.Random,
    damage_override: dict[int, int] | None = None,
) -> float:
    """PUCT prior in (0, 1]: net policy when weights load, else heuristic."""
    heur = _heuristic_prior(select, state, action, rng, damage_override)
    if not net_loaded():
        return heur
    try:
        _ensure_batch(select, state, rng, damage_override)
        key = tuple(action)
        if key in _CACHE_PRIORS:
            return float(_CACHE_PRIORS[key])
        # Multi-select / uncached: single-action forward blended with heur.
        net = load_net()
        if net is None:
            return heur
        svec = encode_state(state)
        avec = encode_action(select, state, action, heur)
        pi = net.policy_priors(svec, [avec])
        alpha = max(0.0, min(1.0, _PRIOR_BLEND))
        return max(1e-3, (1.0 - alpha) * heur + alpha * float(pi[0]))
    except Exception:
        return heur


def net_value(state: State | None) -> float | None:
    """Return network value in [-1, 1], or None if unavailable."""
    if state is None or not net_loaded():
        return None
    try:
        net = load_net()
        if net is None:
            return None
        # Prefer cached value from the last prior batch on this state.
        if _CACHE_VALUE is not None and _CACHE_KEY is not None:
            if _CACHE_KEY[0] == id(state):
                return float(_CACHE_VALUE)
        return float(net.value(encode_state(state)))
    except Exception:
        return None


def blend_leaf_value(heur_squash: float, state: State | None) -> float:
    """Mix heuristic leaf with network value (AlphaZero-style leaf eval)."""
    nv = net_value(state)
    if nv is None:
        return heur_squash
    beta = max(0.0, min(1.0, _VALUE_BLEND))
    return (1.0 - beta) * float(heur_squash) + beta * float(nv)


def assert_weights_loaded() -> bool:
    """Used by verify / smoke tests."""
    return load_net() is not None
