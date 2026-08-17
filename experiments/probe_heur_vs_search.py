"""
For every MAIN decision with >=2 legal attacks, record what the *heuristic*
would pick versus what the agent finally returns.

Separates two different failure modes that look identical from the outside:
  - the damage model is wrong  -> heuristic itself picks the weak attack
  - the search overrides       -> heuristic is right, search/guard vetoes it

Example:
  python experiments/probe_heur_vs_search.py --agent-dir agents/v6 --games 3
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
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--seed-base", type=int, default=9100)
    args = ap.parse_args()

    _setup_paths()
    import h2h
    from cg.api import all_attack, to_observation_class

    names = {a.attackId: a.name for a in all_attack()}
    a_dir = os.path.abspath(args.agent_dir)
    fn = h2h.load_agent(a_dir)
    base = os.path.basename(a_dir)
    mod = next(
        m for k, m in sys.modules.items() if k.startswith("h2h_agent_") and base in k
    )
    deck = h2h._read_deck(a_dir)

    stats = Counter()
    dmg_rows = []

    def probe(obs, *rest):
        if obs.get("select") is None:
            return list(deck)
        out = fn(obs)
        opts = (obs["select"] or {}).get("option") or []
        atk = [(i, o.get("attackId")) for i, o in enumerate(opts) if o.get("type") == 13]
        if len(atk) >= 2:
            o2 = to_observation_class(obs)
            try:
                heur = mod.choose_action(o2.select, o2.current, random.Random(1))
            except Exception:
                heur = [-1]
            hn = next((names.get(a) for i, a in atk if i == heur[0]), "non-attack")
            fnm = next((names.get(a) for i, a in atk if i == out[0]), "non-attack")
            stats[(hn, fnm)] += 1
            dmg_rows.append(
                {names.get(a): mod._effective_damage(a, o2.current) for _, a in atk}
            )
        return out

    from kaggle_environments.envs.cabt.cabt import agents as builtin
    from kaggle_environments import make

    opp = builtin[args.opponent] if args.opponent in builtin else h2h.load_agent(
        os.path.abspath(args.opponent)
    )
    for g in range(args.games):
        random.seed(args.seed_base + g)
        env = make("cabt", debug=True)
        env.run([probe, opp] if g % 2 == 0 else [opp, probe])

    print()
    print(f"=== {base}: heuristic -> final, MAIN decisions with >=2 attacks ===")
    for k, v in sorted(stats.items(), key=lambda x: -x[1]):
        print(f"   {k[0]:>15s} -> {k[1]:<15s} {v}")
    print("   sample effective-damage tables:")
    for r in dmg_rows[:8]:
        print("     ", r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
