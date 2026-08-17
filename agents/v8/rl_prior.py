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


def _rl_enabled() -> bool:
    """Weights only apply when explicitly enabled (default: inert stub)."""
    raw = os.environ.get("CABT_RL_PRIOR")
    if raw is None or raw.strip() == "":
        return False
    return raw.strip().lower() not in ("0", "false", "no", "off")


def action_prior(
    select: SelectData,
    state: State | None,
    action: list[int],
    rng: random.Random,
    damage_override: dict[int, int] | None = None,
) -> float:
    """PUCT prior: heuristic by default; RL only if CABT_RL_PRIOR=1 + weights."""
    if _rl_enabled():
        try:
            w = load_weights()
            if w is not None:
                scored = score_action(select, state, action, w)
                if scored is not None:
                    return float(scored)
        except Exception:
            pass
    return _heuristic_prior(select, state, action, rng, damage_override)
