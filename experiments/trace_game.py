"""
Full event trace of one cabt game: every log line, plus the terminal result and
finish reason. Used to answer "why did that game end on turn 5 with 6-6
prizes?" — a question no existing harness could answer.

Example:
  python experiments/trace_game.py --agent-dir agents/v5 --opponent first --seed 7009
"""

from __future__ import annotations

import argparse
import os
import random
import sys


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
    ap.add_argument("--agent-dir", default="agents/v5")
    ap.add_argument("--opponent", default="first")
    ap.add_argument("--seed", type=int, default=7009)
    ap.add_argument("--we-p0", type=int, default=1)
    ap.add_argument("--max-lines", type=int, default=4000)
    args = ap.parse_args()

    _setup_paths()
    import h2h
    from cg.api import LogType

    a_dir = os.path.abspath(args.agent_dir)
    a_fn = h2h.load_agent(a_dir)
    from kaggle_environments.envs.cabt.cabt import agents as builtin

    opp = builtin[args.opponent] if args.opponent in builtin else h2h.load_agent(
        os.path.abspath(args.opponent)
    )

    names = {int(v): k for k, v in LogType.__members__.items()}

    seen = []

    def wrap(fn, tag):
        def inner(obs, *rest):
            if obs.get("select") is not None:
                for lg in obs.get("logs") or []:
                    seen.append((tag, lg))
            return fn(obs, *rest)

        return inner

    random.seed(args.seed)
    from kaggle_environments import make

    env = make("cabt", debug=True)
    agents = (
        [wrap(a_fn, "US"), wrap(opp, "OPP")]
        if args.we_p0
        else [wrap(opp, "OPP"), wrap(a_fn, "US")]
    )
    steps = env.run(agents)
    last = steps[-1]
    me = 0 if args.we_p0 else 1
    print(f"rewards us={last[me]['reward']} opp={last[1-me]['reward']}")
    print(f"status  us={last[me].get('status')} opp={last[1-me].get('status')}")

    # Deduplicate: both players see overlapping log windows.
    printed = set()
    n = 0
    for tag, lg in seen:
        key = repr(lg)
        if key in printed:
            continue
        printed.add(key)
        t = lg.get("type") if isinstance(lg, dict) else None
        print(f"  {names.get(t, t):<22} {lg}")
        n += 1
        if n >= args.max_lines:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
