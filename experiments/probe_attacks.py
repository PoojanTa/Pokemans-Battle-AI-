"""
Probe which ATTACK the agent actually selects when several are legal.

The sample deck's whole engine is two *conditional* attacks whose printed
damage is 0:

  Hammer-lanche (1046, Mega Abomasnow ex, 2 energy)
      discard top 6, 100 damage per Basic {W} Energy discarded
      -> E[damage] ~= 600 * (W energy fraction of remaining deck)
  Riptide (1042, Kyogre, 1 energy)
      20 damage per Basic {W} Energy in the discard pile, then recycle

If the agent's damage model reads printed damage it scores both at 0 and
prefers Frost Barrier (200 for 3 energy), which is both weaker and a turn
slower. This probe measures how often that happens.

Example:
  python experiments/probe_attacks.py --agent-dir agents/v6 --opponent first --games 10
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from collections import Counter


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _setup_paths() -> None:
    for p in (
        os.path.join(_repo_root(), "scripts"),
        os.path.join(_repo_root(), "sample_submission", "sample_submission"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-dir", default="agents/v6")
    ap.add_argument("--opponent", default="first")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--seed-base", type=int, default=9100)
    args = ap.parse_args()

    _setup_paths()
    import h2h
    from cg.api import all_attack

    atk_name = {a.attackId: a.name for a in all_attack()}

    a_dir = os.path.abspath(args.agent_dir)
    inner = h2h.load_agent(a_dir)
    deck = h2h._read_deck(a_dir)

    chosen = Counter()
    offered = Counter()
    multi = 0

    def probe(obs, *rest):
        nonlocal multi
        if obs.get("select") is None:
            return list(deck)
        out = inner(obs)
        sel = obs["select"]
        opts = sel.get("option") or []
        atk_opts = [(i, o.get("attackId")) for i, o in enumerate(opts) if o.get("type") == 13]
        if len(atk_opts) >= 2:
            multi += 1
            for _, aid in atk_opts:
                offered[atk_name.get(aid, aid)] += 1
            if out:
                for i, aid in atk_opts:
                    if i == out[0]:
                        chosen[atk_name.get(aid, aid)] += 1
        return out

    from kaggle_environments.envs.cabt.cabt import agents as builtin

    opp = builtin[args.opponent] if args.opponent in builtin else h2h.load_agent(
        os.path.abspath(args.opponent)
    )
    from kaggle_environments import make

    wins = 0
    for g in range(args.games):
        random.seed(args.seed_base + g)
        we_p0 = g % 2 == 0
        env = make("cabt", debug=True)
        steps = env.run([probe, opp] if we_p0 else [opp, probe])
        me = 0 if we_p0 else 1
        if (steps[-1][me]["reward"] or 0) > 0:
            wins += 1

    print()
    print(f"=== attack choice probe: {os.path.basename(a_dir)} vs {args.opponent} ===")
    print(f"games={args.games} wins={wins}")
    print(f"decisions with >=2 attack options: {multi}")
    print(f"offered: {dict(offered)}")
    print(f"chosen : {dict(chosen)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
