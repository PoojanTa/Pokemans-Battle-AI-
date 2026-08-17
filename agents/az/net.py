"""Tiny policy+value MLP — pure-Python inference (no torch/numpy at eval).

Architecture
------------
  h = ReLU(W1 @ state + b1)           # STATE_DIM -> H1
  h = ReLU(W2 @ h + b2)               # H1 -> H2
  value = tanh(Wv @ h + bv)           # H2 -> 1

  For each legal action a:
    z = concat(h, a_feat)
    logit = Wp2 @ ReLU(Wp1 @ z + bp1) + bp2

Priors = softmax(logits) over legal actions (masked by construction).
Weights are JSON-serializable nested lists.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Sequence

from encode import ACTION_DIM, STATE_DIM

# Defaults match rl/model_def.py; JSON weights override at load time.
H1 = 128
H2 = 64
PA = 48  # policy hidden


def _relu(xs: list[float]) -> list[float]:
    return [x if x > 0.0 else 0.0 for x in xs]


def _tanh(x: float) -> float:
    # Stable tanh
    if x > 20.0:
        return 1.0
    if x < -20.0:
        return -1.0
    e2 = math.exp(2.0 * x)
    return (e2 - 1.0) / (e2 + 1.0)


def _gemv(W: list[list[float]], x: list[float], b: list[float] | None = None) -> list[float]:
    """y = W @ x + b  (W is out x in). Hot path for ladder CPU."""
    out_n = len(W)
    y = [0.0] * out_n
    x_len = len(x)
    for i in range(out_n):
        row = W[i]
        s = b[i] if b is not None else 0.0
        # Bound by both; weights are rectangular and x is padded to state/action dim.
        n = x_len if x_len <= len(row) else len(row)
        for j in range(n):
            s += row[j] * x[j]
        y[i] = s
    return y


def _softmax(logits: list[float]) -> list[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(min(80.0, z - m)) for z in logits]
    z = sum(exps) or 1.0
    return [e / z for e in exps]


class PolicyValueNet:
    """Inference-only policy/value network."""

    def __init__(self, weights: dict[str, Any]) -> None:
        self.version = str(weights.get("version", "az1"))
        self.state_dim = int(weights.get("state_dim", STATE_DIM))
        self.action_dim = int(weights.get("action_dim", ACTION_DIM))
        self.h1 = int(weights.get("h1", H1))
        self.h2 = int(weights.get("h2", H2))
        self.pa = int(weights.get("pa", PA))
        self.W1 = weights["W1"]
        self.b1 = weights["b1"]
        self.W2 = weights["W2"]
        self.b2 = weights["b2"]
        self.Wv = weights["Wv"]
        self.bv = weights["bv"]
        self.Wp1 = weights["Wp1"]
        self.bp1 = weights["bp1"]
        self.Wp2 = weights["Wp2"]
        self.bp2 = weights["bp2"]
        self.trained_steps = int(weights.get("trained_steps", 0))
        self.meta = weights.get("meta") or {}

    def encode_trunk(self, state: Sequence[float]) -> list[float]:
        x = list(state[: self.state_dim])
        if len(x) < self.state_dim:
            x.extend([0.0] * (self.state_dim - len(x)))
        h = _relu(_gemv(self.W1, x, self.b1))
        h = _relu(_gemv(self.W2, h, self.b2))
        return h

    def value(self, state: Sequence[float]) -> float:
        h = self.encode_trunk(state)
        v = _gemv(self.Wv, h, self.bv)[0]
        return _tanh(v)

    def policy_logits(
        self, state: Sequence[float], actions: Sequence[Sequence[float]]
    ) -> list[float]:
        h = self.encode_trunk(state)
        logits: list[float] = []
        for a in actions:
            af = list(a[: self.action_dim])
            if len(af) < self.action_dim:
                af.extend([0.0] * (self.action_dim - len(af)))
            z = h + af
            p = _relu(_gemv(self.Wp1, z, self.bp1))
            logit = _gemv(self.Wp2, p, self.bp2)[0]
            logits.append(logit)
        return logits

    def policy_priors(
        self, state: Sequence[float], actions: Sequence[Sequence[float]]
    ) -> list[float]:
        return _softmax(self.policy_logits(state, actions))

    def evaluate(
        self, state: Sequence[float], actions: Sequence[Sequence[float]]
    ) -> tuple[float, list[float]]:
        h = self.encode_trunk(state)
        v = _tanh(_gemv(self.Wv, h, self.bv)[0])
        logits: list[float] = []
        for a in actions:
            af = list(a[: self.action_dim])
            if len(af) < self.action_dim:
                af.extend([0.0] * (self.action_dim - len(af)))
            z = h + af
            p = _relu(_gemv(self.Wp1, z, self.bp1))
            logits.append(_gemv(self.Wp2, p, self.bp2)[0])
        return v, _softmax(logits)


_NET: PolicyValueNet | None = None
_LOAD_ATTEMPTED = False


def weight_candidates() -> list[str]:
    names = ("policy_weights.json", "weights.json")
    paths: list[str] = []
    env = os.environ.get("CABT_AZ_WEIGHTS", "").strip()
    if env:
        paths.append(env)
    for name in names:
        paths.append(name)
        paths.append(f"/kaggle_simulations/agent/{name}")
        try:
            here = os.path.dirname(os.path.abspath(__file__))
            paths.append(os.path.join(here, name))
        except NameError:
            pass
    # Dedup preserve order
    out: list[str] = []
    seen: set[str] = set()
    for p in paths:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _net_enabled() -> bool:
    """Full-AZ v6: default ON after soft-π L3f beat net-off 24–16 (60% @ N=40).

    Set CABT_AZ_NET=0 to force heuristic-prior ablation.
    """
    raw = os.environ.get("CABT_AZ_NET", "1")
    return raw.strip().lower() not in ("0", "false", "no", "off")


def load_net(force: bool = False) -> PolicyValueNet | None:
    global _NET, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED and not force:
        return _NET
    _LOAD_ATTEMPTED = True
    if not _net_enabled():
        _NET = None
        return None
    for path in weight_candidates():
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or "W1" not in data:
                continue
            _NET = PolicyValueNet(data)
            return _NET
        except Exception:
            continue
    _NET = None
    return None


def net_loaded() -> bool:
    return load_net() is not None
