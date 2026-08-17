"""Lightweight probability prior for CPU-constrained ISMCTS.

This fork deliberately has no learned-model dependency.  It converts the
existing observation-driven heuristic into a temperature-controlled softmax
prior and keeps the old value API inert.  CABT_AZ_NET is accepted only as an
explicit ablation knob; the default path is always probability-only.
"""
from __future__ import annotations

import math
import os
import random
from typing import Any

from cg.api import OptionType, SelectContext, SelectData, SelectType, State

_TEMPERATURE = max(0.25, float(os.environ.get("CABT_PROB_TEMPERATURE", "0.80")))
_ROOT_NET_CTX = False
_CACHE_KEY: tuple[Any, ...] | None = None
_CACHE_PRIORS: dict[tuple[int, ...], float] = {}


def set_root_net_context(active: bool) -> None:
    global _ROOT_NET_CTX, _CACHE_KEY, _CACHE_PRIORS
    _ROOT_NET_CTX = bool(active)
    if not active:
        _CACHE_KEY = None
        _CACHE_PRIORS = {}


def _heuristic_prior(select: SelectData, state: State | None, action: list[int],
                     rng: random.Random, damage_override=None) -> float:
    from heuristics import _board_features, _score_main_option, choose_action
    if state is None or not action:
        return 0.05
    if select.type == SelectType.MAIN or select.context == SelectContext.MAIN:
        i = action[0]
        if 0 <= i < len(select.option):
            raw = _score_main_option(
                i, select.option[i], state, _board_features(state), damage_override
            )
            # Monotone positive score, retaining the existing heuristic ranking.
            return max(0.05, 1.0 + raw / 220.0)
    return 1.0 if action == choose_action(select, state, rng) else max(0.05, 0.7 - 0.05 * action[0])


def _key(select: SelectData, state: State | None) -> tuple[Any, ...]:
    return (
        id(state), getattr(state, "turn", -1),
        int(select.type) if select else -1,
        int(select.context) if select else -1,
        len(select.option) if select and select.option else 0,
    )


def _observation_bonus(select: SelectData, state: State | None, index: int) -> float:
    """Small visible-state adjustment; no hidden-card templates or guesses."""
    if state is None or not (select.type == SelectType.MAIN or select.context == SelectContext.MAIN):
        return 0.0
    from heuristics import _board_features
    feat = _board_features(state)
    opt = select.option[index]
    # Reward options in states where the existing visible board says they matter.
    if opt.type == OptionType.ATTACK and feat["opp_hp"] < 250:
        return 0.12
    if opt.type == OptionType.ATTACH and feat["energy_need"] > 0:
        return 0.08
    return 0.0


def _ensure_batch(select: SelectData, state: State | None, rng: random.Random,
                  damage_override=None) -> None:
    global _CACHE_KEY, _CACHE_PRIORS
    key = _key(select, state)
    if key == _CACHE_KEY and _CACHE_PRIORS:
        return
    _CACHE_KEY, _CACHE_PRIORS = key, {}
    if select is None or not select.option or select.maxCount != 1 or select.minCount > 1:
        return
    actions = [[i] for i in range(len(select.option))]
    raw = []
    for a in actions:
        score = _heuristic_prior(select, state, a, rng, damage_override)
        raw.append(math.log(max(score, 1e-6)) + _observation_bonus(select, state, a[0]))
    peak = max(raw) if raw else 0.0
    weights = [math.exp((v - peak) / _TEMPERATURE) for v in raw]
    total = sum(weights) or 1.0
    for a, w in zip(actions, weights):
        _CACHE_PRIORS[tuple(a)] = max(1e-3, w / total)


def action_prior(select: SelectData, state: State | None, action: list[int],
                 rng: random.Random, damage_override=None) -> float:
    """Return a normalized Boltzmann prior over visible legal actions."""
    _ensure_batch(select, state, rng, damage_override)
    if tuple(action) in _CACHE_PRIORS:
        return _CACHE_PRIORS[tuple(action)]
    return _heuristic_prior(select, state, action, rng, damage_override)


def net_value(state: State | None) -> None:
    return None


def blend_leaf_value(heur_squash: float, state: State | None) -> float:
    return heur_squash


def net_loaded() -> bool:
    return False


def assert_weights_loaded() -> bool:
    return False
