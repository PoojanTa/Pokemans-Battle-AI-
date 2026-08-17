"""
Game-level diagnostic: play an agent against a baseline / another agent and
record *why* games are won or lost, not just the win rate.

Per game it records:
  - who chose to go first, and which seat actually took turn 1
  - final prize counts on both sides
  - finish reason (Prize0 / Deck0 / NoActivePokemon / ...)
  - turn count, our decision count, wall time
  - MAIN-decision option-type histogram for our side

This is the missing measurement in SESSION_REPORT: every A/B so far compared
win rates between near-identical agents, which cannot say what the policy is
doing wrong. Losing 37% to `first` (pick option 0) is a structural defect, and
this script localises it.

Example:
  python experiments/diag_games.py --agent-dir agents/v5 --opponent first --games 30
  python experiments/diag_games.py --agent-dir agents/v6 --opponent agents/v3 --games 20
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _setup_paths() -> None:
    root = _repo_root()
    for p in (os.path.join(root, "scripts"), os.path.join(root, "sample_submission", "sample_submission")):
        if p not in sys.path:
            sys.path.insert(0, p)


_FINISH_REASON = {
    0: "None",
    1: "Prize0",
    2: "Deck0",
    3: "NoActivePokemon",
    4: "Effect",
    5: "Other",
}


class Probe:
    """Wraps an agent fn and records what it saw / did."""

    def __init__(self, fn, deck):
        self.fn = fn
        self.deck = deck
        self.reset()

    def reset(self):
        self.main_types = Counter()
        self.ctx = Counter()
        self.decisions = 0
        self.time = 0.0
        self.went_first_answer = None
        self.last_state = None
        self.my_index = None
        self.result_log = None

    def __call__(self, obs, *rest):
        if obs.get("select") is None:
            return list(self.deck)
        t0 = time.time()
        out = self.fn(obs)
        self.time += time.time() - t0
        self.decisions += 1
        sel = obs["select"]
        cur = obs.get("current") or {}
        self.my_index = cur.get("yourIndex", self.my_index)
        self.last_state = cur
        for lg in obs.get("logs") or []:
            if isinstance(lg, dict) and lg.get("type") == 23:  # LogType.RESULT
                self.result_log = lg
        try:
            ctx = sel.get("context")
            self.ctx[str(ctx)] += 1
            opts = sel.get("option") or []
            if opts and out:
                i = out[0]
                if 0 <= i < len(opts):
                    self.main_types[str(opts[i].get("type"))] += 1
        except Exception:
            pass
        return out


def _prizes(state, idx):
    try:
        p = state["players"][idx]["prize"]
        return len(p) if p is not None else -1
    except Exception:
        return -1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-dir", default="agents/v5")
    ap.add_argument("--opponent", default="first", help="first|random|<agent dir>")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--seed-base", type=int, default=7000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    _setup_paths()
    import h2h  # scripts/h2h.py

    a_dir = os.path.abspath(args.agent_dir)
    a_raw = h2h.load_agent(a_dir)
    a_deck = h2h._read_deck(a_dir)
    probe = Probe(a_raw, a_deck)

    from kaggle_environments.envs.cabt.cabt import agents as builtin_agents

    if args.opponent in builtin_agents:
        opp_fn = builtin_agents[args.opponent]
        opp_label = args.opponent
    else:
        b_dir = os.path.abspath(args.opponent)
        opp_fn = h2h.load_agent(b_dir)
        opp_label = os.path.basename(b_dir)

    from kaggle_environments import make

    rows = []
    wins = losses = draws = 0
    for g in range(args.games):
        random.seed(args.seed_base + g)
        we_p0 = g % 2 == 0
        probe.reset()
        agents = [probe, opp_fn] if we_p0 else [opp_fn, probe]
        env = make("cabt", debug=True)
        t0 = time.time()
        steps = env.run(agents)
        wall = time.time() - t0
        last = steps[-1]
        me = 0 if we_p0 else 1
        r = last[me]["reward"]
        if r is None:
            res = "error"
        elif r > 0:
            res = "win"
            wins += 1
        elif r < 0:
            res = "loss"
            losses += 1
        else:
            res = "draw"
            draws += 1

        # Terminal state: read from the last observation the env kept.
        st = None
        for j in range(len(steps) - 1, -1, -1):
            for k in range(2):
                o = steps[j][k].get("observation") or {}
                c = o.get("current")
                if c:
                    st = c
                    break
            if st:
                break

        first_player = st.get("firstPlayer") if st else None
        turn = st.get("turn") if st else None
        # The RESULT log carries the real finish reason; the last observation we
        # were handed is a decision stale, so never infer it from prize counts.
        reason = None
        for j in range(len(steps) - 1, max(0, len(steps) - 4), -1):
            for k in range(2):
                for lg in (steps[j][k].get("observation") or {}).get("logs") or []:
                    if isinstance(lg, dict) and lg.get("type") == 23:
                        reason = lg.get("reason")
        if reason is None and probe.result_log is not None:
            reason = probe.result_log.get("reason")
        rows.append(
            {
                "game": g,
                "we_p0": we_p0,
                "result": res,
                "first_player": first_player,
                "we_went_first": (first_player == me) if first_player is not None else None,
                "turn": turn,
                "my_prizes": _prizes(st, me) if st else None,
                "opp_prizes": _prizes(st, 1 - me) if st else None,
                "reason": _FINISH_REASON.get(reason, reason),
                "decisions": probe.decisions,
                "agent_time_s": round(probe.time, 2),
                "wall_s": round(wall, 2),
                "chosen_types": dict(probe.main_types),
                "contexts": dict(probe.ctx),
            }
        )
        print(
            f"[{g+1}/{args.games}] {res:5s} seat={'p0' if we_p0 else 'p1'} "
            f"first={rows[-1]['we_went_first']} turn={turn} "
            f"prizes {rows[-1]['my_prizes']}-{rows[-1]['opp_prizes']} "
            f"reason={rows[-1]['reason']} dec={probe.decisions} "
            f"t={probe.time:.1f}s",
            flush=True,
        )

    n = wins + losses + draws
    print()
    print(f"=== {os.path.basename(a_dir)} vs {opp_label} ===")
    print(f"W/D/L {wins}/{draws}/{losses}   win rate {wins/max(n,1):.1%}")

    for cond in (True, False):
        sub = [r for r in rows if r["we_went_first"] is cond]
        if sub:
            w = sum(1 for r in sub if r["result"] == "win")
            print(f"  we_went_first={cond}: {w}/{len(sub)} = {w/len(sub):.1%}")
    for seat in (True, False):
        sub = [r for r in rows if r["we_p0"] is seat]
        if sub:
            w = sum(1 for r in sub if r["result"] == "win")
            print(f"  seat_p0={seat}: {w}/{len(sub)} = {w/len(sub):.1%}")

    reasons = Counter((r["result"], r["reason"]) for r in rows)
    print("  outcome x reason:", dict(reasons))
    lost = [r for r in rows if r["result"] == "loss"]
    if lost:
        print(
            "  loss avg prizes left: us "
            f"{sum(r['my_prizes'] for r in lost)/len(lost):.2f} "
            f"them {sum(r['opp_prizes'] for r in lost)/len(lost):.2f}"
        )
    won = [r for r in rows if r["result"] == "win"]
    if won:
        print(
            "  win  avg prizes left: us "
            f"{sum(r['my_prizes'] for r in won)/len(won):.2f} "
            f"them {sum(r['opp_prizes'] for r in won)/len(won):.2f}"
        )
    agg = Counter()
    for r in rows:
        agg.update(r["chosen_types"])
    print("  chosen option types:", dict(agg))
    print(f"  mean turn {sum(r['turn'] or 0 for r in rows)/max(len(rows),1):.1f}")
    print(f"  mean agent time/game {sum(r['agent_time_s'] for r in rows)/max(len(rows),1):.1f}s")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
