"""
Run a single local cabt match.

Examples (from repo root, venv active):
  python scripts/run_local_match.py
  python scripts/run_local_match.py --opponent random
  python scripts/run_local_match.py --opponent first
  python scripts/run_local_match.py --opponent self --html result.html
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _ensure_cg_on_path(agent_dir: str) -> None:
    """
    Prefer cg next to the agent (submission layout). Fallback: official sample cg.
    Agents import `cg`; do not mutate official sample files.
    """
    roots = [
        agent_dir,
        os.path.join(_repo_root(), "sample_submission", "sample_submission"),
    ]
    for root in roots:
        cg_dir = os.path.join(root, "cg")
        if os.path.isdir(cg_dir):
            if root not in sys.path:
                sys.path.insert(0, root)
            return
    raise FileNotFoundError(
        "Could not find cg/ package. Expected under agent dir or "
        "sample_submission/sample_submission/."
    )


def load_agent(agent_dir: str):
    agent_dir = os.path.abspath(agent_dir)
    _ensure_cg_on_path(agent_dir)
    main_py = os.path.join(agent_dir, "main.py")
    if not os.path.isfile(main_py):
        raise FileNotFoundError(main_py)

    # Agent cwd-sensitive for deck.csv — keep agent dir first on path and chdir later
    if agent_dir not in sys.path:
        sys.path.insert(0, agent_dir)

    spec = importlib.util.spec_from_file_location("baseline_main", main_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {main_py}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "agent"):
        raise AttributeError(f"{main_py} has no agent()")
    return mod.agent


def resolve_opponent(name: str, agent_fn):
    name = name.lower().strip()
    if name in ("self", "baseline"):
        return agent_fn
    if name in ("random", "first"):
        return name
    raise ValueError(f"Unknown opponent {name!r}; use self|random|first")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one local cabt episode")
    parser.add_argument(
        "--agent-dir",
        default=os.path.join(_repo_root(), "agents", "search"),
        help="Directory containing main.py + deck.csv",
    )
    parser.add_argument(
        "--opponent",
        default="random",
        help="self | random | first",
    )
    parser.add_argument(
        "--html",
        default="",
        help="Optional path to write HTML replay",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed (best-effort; engine also uses device RNG)",
    )
    args = parser.parse_args()

    agent_dir = os.path.abspath(args.agent_dir)
    agent_fn = load_agent(agent_dir)
    opponent = resolve_opponent(args.opponent, agent_fn)

    # deck.csv path fallbacks inside agent; also run with cwd=agent_dir
    prev = os.getcwd()
    try:
        os.chdir(agent_dir)
        from kaggle_environments import make

        env = make("cabt", debug=True)
        if args.seed is not None:
            # kaggle-environments may accept seed via reset; ignore if unsupported
            try:
                env.reset(seed=args.seed)
            except TypeError:
                pass

        steps = env.run([agent_fn, opponent])
        last = steps[-1]
        r0 = last[0]["reward"]
        r1 = last[1]["reward"]
        s0 = last[0].get("status")
        s1 = last[1].get("status")
        print(f"rewards: player0={r0} player1={r1}")
        print(f"status:  player0={s0} player1={s1}")
        print(f"steps:   {len(steps)}")

        if args.html:
            out = args.html
            if not os.path.isabs(out):
                out = os.path.join(prev, out)
            with open(out, "w", encoding="utf-8") as f:
                f.write(env.render(mode="html"))
            print(f"wrote {out}")
    finally:
        os.chdir(prev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
