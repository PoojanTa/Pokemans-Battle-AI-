"""PyTorch PolicyValueNet matching agents/az/net.py inference layout."""
from __future__ import annotations

import json
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

STATE_DIM = 48
ACTION_DIM = 24
# Modestly larger than v1 (64/48/32) — still tiny for CPU ladder inference.
H1 = 128
H2 = 64
PA = 48


class PolicyValueNet(nn.Module):
    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        h1: int = H1,
        h2: int = H2,
        pa: int = PA,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.h1 = h1
        self.h2 = h2
        self.pa = pa
        self.fc1 = nn.Linear(state_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.v_head = nn.Linear(h2, 1)
        self.p1 = nn.Linear(h2 + action_dim, pa)
        self.p2 = nn.Linear(pa, 1)

    def trunk(self, state: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(state))
        return F.relu(self.fc2(h))

    def value(self, state: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.v_head(self.trunk(state))).squeeze(-1)

    def policy_logits(self, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        state: (B, S) or (S,)
        actions: (B, A, D) or (A, D)
        returns logits (B, A) or (A,)
        """
        squeeze = False
        if state.dim() == 1:
            state = state.unsqueeze(0)
            actions = actions.unsqueeze(0)
            squeeze = True
        b, n_a, _ = actions.shape
        h = self.trunk(state)  # (B, H2)
        h_exp = h.unsqueeze(1).expand(-1, n_a, -1)
        z = torch.cat([h_exp, actions], dim=-1)
        logits = self.p2(F.relu(self.p1(z))).squeeze(-1)
        return logits.squeeze(0) if squeeze else logits

    def forward(
        self, state: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v = self.value(state)
        logits = self.policy_logits(state, actions)
        return v, logits


def export_json(
    model: PolicyValueNet,
    path: str,
    trained_steps: int = 0,
    meta: dict[str, Any] | None = None,
    round_digits: int | None = None,
) -> None:
    """Export weights as nested lists for pure-Python inference."""
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    def to_list(t: torch.Tensor) -> Any:
        value = t.tolist()
        if round_digits is None:
            return value

        def rounded(x: Any) -> Any:
            if isinstance(x, list):
                return [rounded(y) for y in x]
            return round(float(x), round_digits)

        return rounded(value)

    payload = {
        "version": "az1",
        "state_dim": model.state_dim,
        "action_dim": model.action_dim,
        "h1": model.h1,
        "h2": model.h2,
        "pa": model.pa,
        "trained_steps": int(trained_steps),
        "meta": meta or {},
        "W1": to_list(sd["fc1.weight"]),
        "b1": to_list(sd["fc1.bias"]),
        "W2": to_list(sd["fc2.weight"]),
        "b2": to_list(sd["fc2.bias"]),
        "Wv": to_list(sd["v_head.weight"]),
        "bv": to_list(sd["v_head.bias"]),
        "Wp1": to_list(sd["p1.weight"]),
        "bp1": to_list(sd["p1.bias"]),
        "Wp2": to_list(sd["p2.weight"]),
        "bp2": to_list(sd["p2.bias"]),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))


def init_orthogonal(model: PolicyValueNet) -> None:
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=1.0)
            nn.init.zeros_(m.bias)
