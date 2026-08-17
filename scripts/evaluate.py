"""
Evaluate an agent over N cabt games; print win / draw / loss summary.

Examples:
  python scripts/evaluate.py --games 10 --opponent random
  python scripts/evaluate.py --games 20 --opponent first
  python scripts/evaluate.py --games 10 --opponent self
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
import traceback


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _load_runner():
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_local_match as rlm

    return rlm


def outcome_from_rewards(r0, r1) -> str:
    """Return win|draw|loss from player0 perspective."""
    if r0 is None or r1 is None:
        return "error"
    if r0 > r1:
        return "win"
    if r0 < r1:
        return "loss"
    return "draw"


def main() -> int:
    parser = argparse.ArgumentParser(description="N-game cabt evaluation")
    parser.add_argument(
        "--agent-dir",
        default=os.path.join(_repo_root(), "agents", "search"),
    )
    parser.add_argument("--opponent", default="random", help="self|random|first")
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument(
        "--swap",
        action="store_true",
        help="Alternate seating (agent as player0 / player1)",
    )
    parser.add_argument(
        "--seed-base",
        type=int,
        default=None,
        help="If set, seed Python RNG with seed_base+game_index each episode",
    )
    args = parser.parse_args()

    rlm = _load_runner()
    agent_dir = os.path.abspath(args.agent_dir)
    agent_fn = rlm.load_agent(agent_dir)
    opp = rlm.resolve_opponent(args.opponent, agent_fn)

    counts = {"win": 0, "draw": 0, "loss": 0, "error": 0, "invalid": 0}
    t0 = time.time()
    prev = os.getcwd()

    try:
        os.chdir(agent_dir)
        from kaggle_environments import make

        for g in range(args.games):
            if args.seed_base is not None:
                random.seed(args.seed_base + g)
            env = make("cabt", debug=True)
            agent_is_p0 = True
            if args.swap and (g % 2 == 1):
                agents = [opp, agent_fn]
                agent_is_p0 = False
            else:
                agents = [agent_fn, opp]

            try:
                steps = env.run(agents)
                last = steps[-1]
                # Map rewards to agent perspective
                if agent_is_p0:
                    r_agent, r_opp = last[0]["reward"], last[1]["reward"]
                    st_agent = last[0].get("status")
                else:
                    r_agent, r_opp = last[1]["reward"], last[0]["reward"]
                    st_agent = last[1].get("status")

                if st_agent == "INVALID":
                    counts["invalid"] += 1
                    result = "error"
                else:
                    result = outcome_from_rewards(r_agent, r_opp)
                counts[result] += 1
                print(
                    f"[{g + 1}/{args.games}] {result}  "
                    f"reward={r_agent} opp={r_opp} status={st_agent} steps={len(steps)}"
                )
            except Exception as exc:
                counts["error"] += 1
                print(f"[{g + 1}/{args.games}] error: {exc}")
                traceback.print_exc()
    finally:
        os.chdir(prev)

    elapsed = time.time() - t0
    played = args.games
    wins = counts["win"]
    print()
    print("=== Summary ===")
    print(f"agent:     {agent_dir}")
    print(f"opponent:  {args.opponent}")
    print(f"games:     {played}")
    print(f"wins:      {counts['win']}")
    print(f"draws:     {counts['draw']}")
    print(f"losses:    {counts['loss']}")
    print(f"errors:    {counts['error']}")
    print(f"invalid:   {counts['invalid']}")
    decided = counts["win"] + counts["loss"] + counts["draw"]
    if decided:
        print(f"win rate:  {wins / decided:.1%} (of {decided} finished)")
    print(f"elapsed:   {elapsed:.1f}s ({elapsed / max(played, 1):.1f}s/game)")
    return 0 if counts["error"] == 0 and counts["invalid"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
