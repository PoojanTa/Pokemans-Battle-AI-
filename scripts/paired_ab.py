"""
Paired A/B evaluation for cabt agents.

cabt's native battle RNG is not seedable from Python, so true identical
episodes are unavailable. This harness still pairs trials by:
  - shared trial index + seating (swap)
  - shared Python RNG seed per trial (agent + "random" opponent)

Reports win rates, paired win-delta, and a normal-approx 95% CI on the
paired difference. Use for adoption decisions instead of unpaired batches.

Examples:
  python scripts/paired_ab.py --agent-a agents/search --agent-b agents/mcts \\
      --opponent first --games 40 --swap
  python scripts/paired_ab.py --agent-a agents/search --agent-b agents/search_leaf \\
      --opponent random --games 50 --swap --seed-base 1000
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
import traceback
from dataclasses import dataclass


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _load_runner():
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_local_match as rlm

    return rlm


def outcome_from_rewards(r_agent, r_opp) -> str:
    if r_agent is None or r_opp is None:
        return "error"
    if r_agent > r_opp:
        return "win"
    if r_agent < r_opp:
        return "loss"
    return "draw"


def _wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return ((centre - margin) / denom, (centre + margin) / denom)


@dataclass
class TrialResult:
    outcome: str
    reward: float | None
    opp_reward: float | None
    status: str | None
    steps: int
    invalid: bool


def _run_one(
    *,
    make,
    agent_fn,
    opp,
    agent_is_p0: bool,
    seed: int,
) -> TrialResult:
    random.seed(seed)
    env = make("cabt", debug=True)
    agents = [agent_fn, opp] if agent_is_p0 else [opp, agent_fn]
    try:
        steps = env.run(agents)
        last = steps[-1]
        if agent_is_p0:
            r_agent, r_opp = last[0]["reward"], last[1]["reward"]
            st_agent = last[0].get("status")
        else:
            r_agent, r_opp = last[1]["reward"], last[0]["reward"]
            st_agent = last[1].get("status")
        invalid = st_agent == "INVALID"
        if invalid:
            outcome = "error"
        else:
            outcome = outcome_from_rewards(r_agent, r_opp)
        return TrialResult(outcome, r_agent, r_opp, st_agent, len(steps), invalid)
    except Exception as exc:
        traceback.print_exc()
        return TrialResult("error", None, None, f"exc:{exc}", 0, False)


def _load_agent_fresh(rlm, agent_dir: str):
    """Load agent module; unique module name avoids cache collisions across dirs."""
    import importlib.util

    agent_dir = os.path.abspath(agent_dir)
    rlm._ensure_cg_on_path(agent_dir)
    main_py = os.path.join(agent_dir, "main.py")
    safe = "".join(ch if ch.isalnum() else "_" for ch in agent_dir)[-80:]
    mod_name = f"paired_agent_{safe}"
    spec = importlib.util.spec_from_file_location(mod_name, main_py)
    if spec is None or spec.loader is None:
        raise ImportError(main_py)
    if agent_dir not in sys.path:
        sys.path.insert(0, agent_dir)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod.agent


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired A/B cabt evaluation")
    parser.add_argument("--agent-a", required=True, help="Baseline / control agent dir")
    parser.add_argument("--agent-b", required=True, help="Challenger agent dir")
    parser.add_argument("--opponent", default="first", help="self|random|first")
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument(
        "--swap",
        action="store_true",
        help="Alternate seating (matched across A and B)",
    )
    parser.add_argument("--seed-base", type=int, default=42)
    parser.add_argument("--label-a", default="A")
    parser.add_argument("--label-b", default="B")
    args = parser.parse_args()

    rlm = _load_runner()
    dir_a = os.path.abspath(args.agent_a)
    dir_b = os.path.abspath(args.agent_b)

    # Resolve opponent once (built-ins don't need agent_fn; self uses A)
    agent_a = _load_agent_fresh(rlm, dir_a)
    agent_b = _load_agent_fresh(rlm, dir_b)
    if args.opponent.lower().strip() == "self":
        raise SystemExit("paired_ab --opponent self is ambiguous; pick first|random")
    opp = rlm.resolve_opponent(args.opponent, agent_a)

    counts_a = {"win": 0, "draw": 0, "loss": 0, "error": 0}
    counts_b = {"win": 0, "draw": 0, "loss": 0, "error": 0}
    invalid_a = invalid_b = 0
    # Paired: +1 if B won and A didn't; -1 if A won and B didn't; 0 else
    paired_diffs: list[float] = []
    both_decided = 0
    b_better = a_better = same = 0

    t0 = time.time()
    prev = os.getcwd()
    # cwd must be agent dir for deck.csv — switch per game
    try:
        from kaggle_environments import make

        for g in range(args.games):
            agent_is_p0 = not (args.swap and (g % 2 == 1))
            seed = args.seed_base + g

            os.chdir(dir_a)
            # Reload path for cg; agent closures already bound
            if dir_a not in sys.path:
                sys.path.insert(0, dir_a)
            ra = _run_one(
                make=make, agent_fn=agent_a, opp=opp, agent_is_p0=agent_is_p0, seed=seed
            )

            os.chdir(dir_b)
            if dir_b not in sys.path:
                sys.path.insert(0, dir_b)
            rb = _run_one(
                make=make, agent_fn=agent_b, opp=opp, agent_is_p0=agent_is_p0, seed=seed
            )

            if ra.invalid:
                invalid_a += 1
            if rb.invalid:
                invalid_b += 1
            counts_a[ra.outcome] = counts_a.get(ra.outcome, 0) + 1
            counts_b[rb.outcome] = counts_b.get(rb.outcome, 0) + 1

            seat = "p0" if agent_is_p0 else "p1"
            print(
                f"[{g + 1}/{args.games}] seed={seed} seat={seat}  "
                f"{args.label_a}={ra.outcome}({ra.reward})  "
                f"{args.label_b}={rb.outcome}({rb.reward})",
                flush=True,
            )

            if ra.outcome in ("win", "loss", "draw") and rb.outcome in (
                "win",
                "loss",
                "draw",
            ):
                both_decided += 1
                wa = 1.0 if ra.outcome == "win" else 0.0
                wb = 1.0 if rb.outcome == "win" else 0.0
                d = wb - wa
                paired_diffs.append(d)
                if d > 0:
                    b_better += 1
                elif d < 0:
                    a_better += 1
                else:
                    same += 1
    finally:
        os.chdir(prev)

    elapsed = time.time() - t0
    decided_a = counts_a["win"] + counts_a["loss"] + counts_a["draw"]
    decided_b = counts_b["win"] + counts_b["loss"] + counts_b["draw"]
    wr_a = counts_a["win"] / decided_a if decided_a else 0.0
    wr_b = counts_b["win"] / decided_b if decided_b else 0.0
    ci_a = _wilson_ci(counts_a["win"], decided_a)
    ci_b = _wilson_ci(counts_b["win"], decided_b)

    mean_d = sum(paired_diffs) / len(paired_diffs) if paired_diffs else 0.0
    if len(paired_diffs) >= 2:
        var = sum((x - mean_d) ** 2 for x in paired_diffs) / (len(paired_diffs) - 1)
        se = math.sqrt(var / len(paired_diffs))
    else:
        se = 0.0
    z = 1.96
    d_lo, d_hi = mean_d - z * se, mean_d + z * se

    # Adoption hint: challenger clearly better if mean delta>0 and CI mostly above 0,
    # or at least not clearly worse (upper bound of CI on delta > small negative).
    clearly_better = mean_d > 0 and d_lo > 0
    clearly_worse = mean_d < 0 and d_hi < 0
    if clearly_better:
        adopt_hint = "ADOPT_CANDIDATE (paired delta CI > 0)"
    elif clearly_worse:
        adopt_hint = "REJECT (paired delta CI < 0)"
    elif mean_d >= 0:
        adopt_hint = "HOLD / needs more games (non-negative but CI crosses 0)"
    else:
        adopt_hint = "LEAN_REJECT (negative mean; CI crosses 0)"

    print()
    print("=== Paired A/B Summary ===")
    print(f"agent_a ({args.label_a}): {dir_a}")
    print(f"agent_b ({args.label_b}): {dir_b}")
    print(f"opponent:  {args.opponent}")
    print(f"games:     {args.games}  swap={args.swap}  seed_base={args.seed_base}")
    print(
        f"{args.label_a}: W/D/L {counts_a['win']}/{counts_a['draw']}/{counts_a['loss']}  "
        f"err={counts_a['error']} inv={invalid_a}  wr={wr_a:.1%}  "
        f"Wilson95=[{ci_a[0]:.1%},{ci_a[1]:.1%}]"
    )
    print(
        f"{args.label_b}: W/D/L {counts_b['win']}/{counts_b['draw']}/{counts_b['loss']}  "
        f"err={counts_b['error']} inv={invalid_b}  wr={wr_b:.1%}  "
        f"Wilson95=[{ci_b[0]:.1%},{ci_b[1]:.1%}]"
    )
    print(
        f"paired:    decided={both_decided}  "
        f"B_better={b_better} A_better={a_better} same={same}"
    )
    print(
        f"delta(B-A): mean={mean_d:+.3f}  SE={se:.3f}  "
        f"95%CI=[{d_lo:+.3f},{d_hi:+.3f}]  ({mean_d * 100:+.1f} pp)"
    )
    print(f"adopt_hint: {adopt_hint}")
    print(f"elapsed:   {elapsed:.1f}s ({elapsed / max(args.games, 1):.1f}s/paired-trial)")
    bad = (
        counts_a["error"]
        or counts_b["error"]
        or invalid_a
        or invalid_b
    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
