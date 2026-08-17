"""
Replay / loss mining vs `first` (or other opponents).

Wraps an agent, logs MAIN-phase decisions, and on losses summarizes:
  - option-type histogram of choices
  - END when ATTACK was available
  - ATTACH / EVOLVE / PLAY / ATTACK rates

Example:
  python experiments/mine_losses.py --agent-dir agents/search --games 20 --out experiments/loss_mine_search.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import Counter
from typing import Any


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _setup_paths() -> None:
    root = _repo_root()
    scripts = os.path.join(root, "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    sample = os.path.join(root, "sample_submission", "sample_submission")
    if sample not in sys.path:
        sys.path.insert(0, sample)


def _option_type_name(opt) -> str:
    try:
        t = opt.type
        # IntEnum: prefer .name; str(enum) may be bare int under some imports.
        name = getattr(t, "name", None)
        if name:
            return str(name)
        return str(t).split(".")[-1]
    except Exception:
        return "?"


_OPTION_TYPE_BY_VALUE = {
    7: "PLAY",
    8: "ATTACH",
    9: "EVOLVE",
    10: "ABILITY",
    11: "DISCARD",
    12: "RETREAT",
    13: "ATTACK",
    14: "END",
}


def _normalize_type_name(name: str) -> str:
    if name in _OPTION_TYPE_BY_VALUE.values():
        return name
    try:
        return _OPTION_TYPE_BY_VALUE.get(int(name), name)
    except Exception:
        return name


def analyze_game_log(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    type_counts: Counter[str] = Counter()
    end_with_attack = 0
    main_n = 0
    for d in decisions:
        avail = [_normalize_type_name(x) for x in (d.get("available") or [])]
        chosen_raw = d.get("chosen_type")
        if isinstance(chosen_raw, list):
            chosen = _normalize_type_name(chosen_raw[0]) if chosen_raw else "?"
        else:
            chosen = _normalize_type_name(str(chosen_raw or "?"))
        # MAIN-ish: has END/ATTACK/ATTACH or numeric MAIN select_type 0
        st = str(d.get("select_type") or "")
        ctx = str(d.get("context") or "")
        mainish = (
            st in ("MAIN", "SelectType.MAIN", "0")
            or ctx in ("MAIN", "SelectContext.MAIN", "0")
            or "ATTACK" in avail
            or "END" in avail
        )
        if not mainish:
            continue
        main_n += 1
        type_counts[chosen] += 1
        if chosen == "END" and "ATTACK" in avail:
            end_with_attack += 1
    return {
        "mainish_decisions": main_n,
        "chosen_types": dict(type_counts),
        "end_when_attack_available": end_with_attack,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Mine loss decisions vs opponent")
    parser.add_argument("--agent-dir", default=os.path.join(_repo_root(), "agents", "search"))
    parser.add_argument("--opponent", default="first")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--swap", action="store_true", default=True)
    parser.add_argument(
        "--out",
        default=os.path.join(_repo_root(), "experiments", "loss_mine.jsonl"),
    )
    args = parser.parse_args()

    _setup_paths()
    import run_local_match as rlm
    from cg.api import SelectContext, SelectType, to_observation_class

    agent_dir = os.path.abspath(args.agent_dir)
    base_agent = rlm.load_agent(agent_dir)
    opp = rlm.resolve_opponent(args.opponent, base_agent)

    game_decisions: list[dict[str, Any]] = []

    def wrapped(obs_dict: dict) -> list[int]:
        obs = to_observation_class(obs_dict)
        record: dict[str, Any] | None = None
        if obs.select is not None and obs.select.option:
            avail = [_option_type_name(o) for o in obs.select.option]
            record = {
                "turn": obs.current.turn if obs.current else None,
                "select_type": str(obs.select.type).split(".")[-1],
                "context": str(obs.select.context).split(".")[-1],
                "available": avail,
                "n_options": len(avail),
            }
        choice = base_agent(obs_dict)
        if record is not None:
            chosen_types = []
            for idx in choice:
                if isinstance(idx, int) and 0 <= idx < len(obs.select.option):
                    chosen_types.append(_option_type_name(obs.select.option[idx]))
            record["choice"] = list(choice)
            record["chosen_type"] = chosen_types[0] if len(chosen_types) == 1 else chosen_types
            # Only keep interesting / MAIN-heavy rows to bound log size
            st = obs.select.type
            ctx = obs.select.context
            if (
                st == SelectType.MAIN
                or ctx == SelectContext.MAIN
                or "ATTACK" in record["available"]
                or "END" in record["available"]
            ):
                game_decisions.append(record)
        return choice

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    summary = {"win": 0, "loss": 0, "draw": 0, "error": 0, "invalid": 0}
    loss_stats: list[dict[str, Any]] = []
    t0 = time.time()
    prev = os.getcwd()

    try:
        os.chdir(agent_dir)
        from kaggle_environments import make

        with open(out_path, "w", encoding="utf-8") as fout:
            for g in range(args.games):
                game_decisions = []
                env = make("cabt", debug=True)
                agent_is_p0 = True
                if args.swap and (g % 2 == 1):
                    agents = [opp, wrapped]
                    agent_is_p0 = False
                else:
                    agents = [wrapped, opp]

                try:
                    steps = env.run(agents)
                    last = steps[-1]
                    if agent_is_p0:
                        r_agent, r_opp = last[0]["reward"], last[1]["reward"]
                        st_agent = last[0].get("status")
                    else:
                        r_agent, r_opp = last[1]["reward"], last[0]["reward"]
                        st_agent = last[1].get("status")

                    if st_agent == "INVALID":
                        summary["invalid"] += 1
                        result = "error"
                    elif r_agent is None or r_opp is None:
                        summary["error"] += 1
                        result = "error"
                    elif r_agent > r_opp:
                        summary["win"] += 1
                        result = "win"
                    elif r_agent < r_opp:
                        summary["loss"] += 1
                        result = "loss"
                    else:
                        summary["draw"] += 1
                        result = "draw"

                    analysis = analyze_game_log(game_decisions)
                    row = {
                        "game": g + 1,
                        "result": result,
                        "reward": r_agent,
                        "opp_reward": r_opp,
                        "status": st_agent,
                        "steps": len(steps),
                        "analysis": analysis,
                        "decisions": game_decisions if result == "loss" else [],
                    }
                    if result == "loss":
                        loss_stats.append(analysis)
                    fout.write(json.dumps(row) + "\n")
                    print(
                        f"[{g + 1}/{args.games}] {result}  "
                        f"end_w_atk={analysis['end_when_attack_available']}  "
                        f"types={analysis['chosen_types']}"
                    )
                except Exception as exc:
                    summary["error"] += 1
                    print(f"[{g + 1}/{args.games}] error: {exc}")
                    traceback.print_exc()
    finally:
        os.chdir(prev)

    # Aggregate loss insights
    agg_types: Counter[str] = Counter()
    end_atk = 0
    for a in loss_stats:
        agg_types.update(a.get("chosen_types") or {})
        end_atk += int(a.get("end_when_attack_available") or 0)

    print()
    print("=== Summary ===")
    print(f"agent:    {agent_dir}")
    print(f"opponent: {args.opponent}")
    print(f"games:    {args.games}")
    print(f"W/D/L:    {summary['win']}/{summary['draw']}/{summary['loss']}")
    print(f"invalid:  {summary['invalid']}")
    print(f"losses:   {len(loss_stats)}")
    print(f"loss chosen_types: {dict(agg_types)}")
    print(f"loss END-when-ATTACK count (sum over games): {end_atk}")
    print(f"log:      {out_path}")
    print(f"elapsed:  {time.time() - t0:.1f}s")

    insight_path = os.path.splitext(out_path)[0] + "_insight.txt"
    with open(insight_path, "w", encoding="utf-8") as f:
        f.write(f"W/D/L {summary['win']}/{summary['draw']}/{summary['loss']}\n")
        f.write(f"loss chosen_types: {dict(agg_types)}\n")
        f.write(f"loss END-when-ATTACK (sum): {end_atk}\n")
        f.write(
            "Insight: if END-when-ATTACK > 0, raise ATTACK vs END in MAIN heuristic / "
            "search candidates; if PLAY dominates losses, tighten play score thresholds.\n"
        )
    print(f"insight:  {insight_path}")
    return 0 if summary["invalid"] == 0 and summary["error"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
