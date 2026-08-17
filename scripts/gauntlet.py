"""
Fixed-panel gauntlet benchmark for cabt agents (SESSION_REPORT §6.2 / W2).

Runs the challenger against a diverse opponent panel with seats swapped every
game. Optionally pairs two challengers on identical (opponent, seed, seat)
trials so A/B variance is halved relative to unpaired batches.

cabt's native battle RNG is not seedable from Python; `random.seed` still pins
agent-side RNG and gives a reproducible trial index.

Examples:
  python scripts/gauntlet.py --agent agents/v3 --games 60
  python scripts/gauntlet.py --agent-a agents/v3 --agent-b agents/v4 --games 60
  python scripts/gauntlet.py --agent agents/v3 --games 20 --quick
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone


# Strong self-policies (v3/v5) added for v6 gating. `kanga` is the held-out
# family: exclude it during iteration via --panel without kanga; include it
# only at the final paired gate.
DEFAULT_PANEL = [
    ("search", "agents/search"),
    ("v2", "agents/v2"),
    ("zacian2", "agents/v2_zacian2"),
    ("lucario2", "agents/v2_lucario2"),
    ("koraidon", "agents/v2_koraidon"),
    ("v3", "agents/v3"),
    ("v5", "agents/v5"),
    ("kanga", "agents/v2_kanga"),  # held-out; check only at final gate
]

# Panel used during iterative A/Bs (excludes held-out kanga).
ITER_PANEL = [p for p in DEFAULT_PANEL if p[0] != "kanga"]
HELD_OUT_LABELS = ("kanga",)


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return ((centre - margin) / denom, (centre + margin) / denom)


def _load_h2h():
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import h2h

    return h2h


@dataclass
class PairStats:
    label: str
    wins: int = 0
    losses: int = 0
    draws: int = 0
    errors: int = 0
    invalid: int = 0

    @property
    def decided(self) -> int:
        return self.wins + self.losses + self.draws

    @property
    def wr(self) -> float:
        return self.wins / self.decided if self.decided else 0.0


@dataclass
class AgentPanelResult:
    agent_dir: str
    name: str
    per_opp: dict[str, PairStats] = field(default_factory=dict)

    @property
    def total(self) -> PairStats:
        t = PairStats(label="TOTAL")
        for s in self.per_opp.values():
            t.wins += s.wins
            t.losses += s.losses
            t.draws += s.draws
            t.errors += s.errors
            t.invalid += s.invalid
        return t


def _run_game(make, agent_fn, opp_fn, agent_is_p0: bool, seed: int):
    random.seed(seed)
    env = make("cabt", debug=True)
    agents = [agent_fn, opp_fn] if agent_is_p0 else [opp_fn, agent_fn]
    steps = env.run(agents)
    last = steps[-1]
    if agent_is_p0:
        ra, rb = last[0]["reward"], last[1]["reward"]
        sa = last[0].get("status")
    else:
        ra, rb = last[1]["reward"], last[0]["reward"]
        sa = last[1].get("status")
    return ra, rb, sa, len(steps)


def _record(stats: PairStats, ra, rb, status) -> str:
    if status == "INVALID":
        stats.invalid += 1
        stats.errors += 1
        return "invalid"
    if ra is None or rb is None:
        stats.errors += 1
        return "error"
    if ra > rb:
        stats.wins += 1
        return "win"
    if rb > ra:
        stats.losses += 1
        return "loss"
    stats.draws += 1
    return "draw"


def _print_agent_summary(res: AgentPanelResult) -> None:
    print()
    print(f"=== Gauntlet: {res.name} ({res.agent_dir}) ===")
    print(f"{'opponent':<12} {'W':>4} {'L':>4} {'D':>3} {'err':>4} {'WR':>7}  Wilson95")
    wrs: list[float] = []
    for label, s in res.per_opp.items():
        lo, hi = _wilson(s.wins, s.decided)
        wrs.append(s.wr)
        print(
            f"{label:<12} {s.wins:4d} {s.losses:4d} {s.draws:3d} {s.errors:4d} "
            f"{s.wr:6.1%}  [{lo:.1%},{hi:.1%}]"
        )
    tot = res.total
    lo, hi = _wilson(tot.wins, tot.decided)
    mean_wr = sum(wrs) / len(wrs) if wrs else 0.0
    # Pooled Wilson on all decided games; also report unweighted panel mean.
    print("-" * 64)
    print(
        f"{'POOLED':<12} {tot.wins:4d} {tot.losses:4d} {tot.draws:3d} {tot.errors:4d} "
        f"{tot.wr:6.1%}  [{lo:.1%},{hi:.1%}]"
    )
    print(f"panel mean WR (unweighted): {mean_wr:.1%}")
    if lo >= 0.45:
        print("gate: Wilson lower bound >= 45%  PASS")
    else:
        print("gate: Wilson lower bound >= 45%  FAIL")


def _append_csv(
    path: str,
    *,
    agent: str,
    mode: str,
    games_per: int,
    seed_base: int,
    res: AgentPanelResult,
    elapsed: float,
    note: str,
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    write_header = not os.path.isfile(path) or os.path.getsize(path) == 0
    tot = res.total
    lo, hi = _wilson(tot.wins, tot.decided)
    mean_wr = (
        sum(s.wr for s in res.per_opp.values()) / len(res.per_opp) if res.per_opp else 0.0
    )
    per = ";".join(
        f"{lab}:{s.wins}/{s.losses}/{s.draws}" for lab, s in res.per_opp.items()
    )
    row = {
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "agent": agent,
        "mode": mode,
        "games_per_opp": games_per,
        "seed_base": seed_base,
        "pooled_w": tot.wins,
        "pooled_l": tot.losses,
        "pooled_d": tot.draws,
        "pooled_err": tot.errors,
        "pooled_wr": f"{tot.wr:.4f}",
        "wilson_lo": f"{lo:.4f}",
        "wilson_hi": f"{hi:.4f}",
        "panel_mean_wr": f"{mean_wr:.4f}",
        "elapsed_s": f"{elapsed:.1f}",
        "per_opp": per,
        "note": note,
        "budget_cap": os.environ.get("CABT_BUDGET_CAP", ""),
    }
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)


def _run_panel(
    *,
    make,
    h2h,
    agent_dir: str,
    agent_name: str,
    panel: list[tuple[str, str]],
    games: int,
    seed_base: int,
    quiet: bool,
) -> AgentPanelResult:
    agent_fn = h2h.load_agent(agent_dir)
    res = AgentPanelResult(agent_dir=agent_dir, name=agent_name)
    for opp_i, (opp_label, opp_dir) in enumerate(panel):
        opp_dir_abs = os.path.abspath(os.path.join(_repo_root(), opp_dir))
        if not os.path.isdir(opp_dir_abs):
            raise FileNotFoundError(opp_dir_abs)
        opp_fn = h2h.load_agent(opp_dir_abs)
        stats = PairStats(label=opp_label)
        res.per_opp[opp_label] = stats
        for g in range(games):
            # Paired-seed: same seed for both seat orderings of pairing index g//2.
            pair_idx = g // 2
            agent_is_p0 = g % 2 == 0
            seed = seed_base + opp_i * 10_000 + pair_idx
            try:
                ra, rb, status, nsteps = _run_game(
                    make, agent_fn, opp_fn, agent_is_p0, seed
                )
                outcome = _record(stats, ra, rb, status)
            except Exception as exc:
                stats.errors += 1
                outcome = f"exc:{exc}"
                if not quiet:
                    traceback.print_exc()
                nsteps = 0
            if not quiet:
                seat = "p0" if agent_is_p0 else "p1"
                print(
                    f"[{agent_name} vs {opp_label} {g + 1}/{games}] "
                    f"seed={seed} seat={seat} {outcome} steps={nsteps}",
                    flush=True,
                )
    return res


def _run_paired_panel(
    *,
    make,
    h2h,
    dir_a: str,
    name_a: str,
    dir_b: str,
    name_b: str,
    panel: list[tuple[str, str]],
    games: int,
    seed_base: int,
    quiet: bool,
) -> tuple[AgentPanelResult, AgentPanelResult, list[float]]:
    """Run A and B on identical (opp, seed, seat) trials; return paired deltas."""
    fn_a = h2h.load_agent(dir_a)
    fn_b = h2h.load_agent(dir_b)
    res_a = AgentPanelResult(agent_dir=dir_a, name=name_a)
    res_b = AgentPanelResult(agent_dir=dir_b, name=name_b)
    paired_diffs: list[float] = []

    for opp_i, (opp_label, opp_dir) in enumerate(panel):
        opp_dir_abs = os.path.abspath(os.path.join(_repo_root(), opp_dir))
        if not os.path.isdir(opp_dir_abs):
            raise FileNotFoundError(opp_dir_abs)
        opp_fn = h2h.load_agent(opp_dir_abs)
        stats_a = PairStats(label=opp_label)
        stats_b = PairStats(label=opp_label)
        res_a.per_opp[opp_label] = stats_a
        res_b.per_opp[opp_label] = stats_b

        for g in range(games):
            pair_idx = g // 2
            agent_is_p0 = g % 2 == 0
            seed = seed_base + opp_i * 10_000 + pair_idx
            seat = "p0" if agent_is_p0 else "p1"

            try:
                ra_a, rb_a, st_a, steps_a = _run_game(
                    make, fn_a, opp_fn, agent_is_p0, seed
                )
                out_a = _record(stats_a, ra_a, rb_a, st_a)
            except Exception as exc:
                stats_a.errors += 1
                out_a = f"exc:{exc}"
                steps_a = 0
                if not quiet:
                    traceback.print_exc()

            try:
                ra_b, rb_b, st_b, steps_b = _run_game(
                    make, fn_b, opp_fn, agent_is_p0, seed
                )
                out_b = _record(stats_b, ra_b, rb_b, st_b)
            except Exception as exc:
                stats_b.errors += 1
                out_b = f"exc:{exc}"
                steps_b = 0
                if not quiet:
                    traceback.print_exc()

            # Paired win indicator for B − A on this identical trial.
            wa = 1.0 if out_a == "win" else (0.0 if out_a in ("loss", "draw") else None)
            wb = 1.0 if out_b == "win" else (0.0 if out_b in ("loss", "draw") else None)
            if wa is not None and wb is not None:
                paired_diffs.append(wb - wa)

            if not quiet:
                print(
                    f"[pair vs {opp_label} {g + 1}/{games}] seed={seed} seat={seat}  "
                    f"{name_a}={out_a}({steps_a})  {name_b}={out_b}({steps_b})",
                    flush=True,
                )

    return res_a, res_b, paired_diffs


def main() -> int:
    ap = argparse.ArgumentParser(description="cabt fixed-panel gauntlet (W2)")
    ap.add_argument("--agent", default="", help="Single challenger agent dir")
    ap.add_argument("--agent-a", default="", help="Baseline for paired A/B")
    ap.add_argument("--agent-b", default="", help="Challenger for paired A/B")
    ap.add_argument("--games", type=int, default=60, help="Games per opponent (seats swapped)")
    ap.add_argument("--seed-base", type=int, default=20260803)
    ap.add_argument("--label", default="")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument(
        "--log",
        default=os.path.join(_repo_root(), "experiments", "gauntlet_log.csv"),
    )
    ap.add_argument("--note", default="")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument(
        "--quick",
        action="store_true",
        help="Force --games 12 (smoke / wiring check)",
    )
    ap.add_argument(
        "--panel",
        default="",
        help="Comma-separated subset of panel labels "
        "(search,v2,zacian2,lucario2,koraidon,v3,v5,kanga)",
    )
    ap.add_argument(
        "--iter",
        action="store_true",
        help="Use ITER_PANEL (excludes held-out kanga) for iteration A/Bs",
    )
    args = ap.parse_args()

    if args.quick:
        args.games = min(args.games, 12)

    panel = list(DEFAULT_PANEL)
    if args.iter:
        panel = list(ITER_PANEL)
    if args.panel.strip():
        want = {x.strip() for x in args.panel.split(",") if x.strip()}
        panel = [p for p in DEFAULT_PANEL if p[0] in want]
        if not panel:
            raise SystemExit(f"empty panel after filter {want!r}")

    paired = bool(args.agent_a and args.agent_b)
    single = bool(args.agent)
    if paired == single:
        raise SystemExit("provide exactly one of: --agent  OR  --agent-a + --agent-b")

    h2h = _load_h2h()
    from kaggle_environments import make

    t0 = time.time()
    if paired:
        dir_a = os.path.abspath(args.agent_a)
        dir_b = os.path.abspath(args.agent_b)
        name_a = args.label_a or os.path.basename(dir_a)
        name_b = args.label_b or os.path.basename(dir_b)
        res_a, res_b, diffs = _run_paired_panel(
            make=make,
            h2h=h2h,
            dir_a=dir_a,
            name_a=name_a,
            dir_b=dir_b,
            name_b=name_b,
            panel=panel,
            games=args.games,
            seed_base=args.seed_base,
            quiet=args.quiet,
        )
        elapsed = time.time() - t0
        _print_agent_summary(res_a)
        _print_agent_summary(res_b)

        mean_d = sum(diffs) / len(diffs) if diffs else 0.0
        if len(diffs) >= 2:
            var = sum((x - mean_d) ** 2 for x in diffs) / (len(diffs) - 1)
            se = math.sqrt(var / len(diffs))
        else:
            se = 0.0
        d_lo, d_hi = mean_d - 1.96 * se, mean_d + 1.96 * se
        print()
        print("=== Paired panel delta (B - A) ===")
        print(f"paired trials={len(diffs)}  mean={mean_d:+.3f}  "
              f"95%CI=[{d_lo:+.3f},{d_hi:+.3f}]  ({mean_d * 100:+.1f} pp)")
        if mean_d > 0 and d_lo > 0:
            print("verdict: B clearly stronger on gauntlet")
        elif mean_d < 0 and d_hi < 0:
            print("verdict: A clearly stronger on gauntlet")
        elif mean_d >= 0:
            print("verdict: inconclusive / non-negative (needs more games)")
        else:
            print("verdict: inconclusive / lean A")

        note = args.note or f"paired {name_a} vs {name_b}"
        _append_csv(
            args.log,
            agent=dir_a,
            mode="gauntlet_paired_a",
            games_per=args.games,
            seed_base=args.seed_base,
            res=res_a,
            elapsed=elapsed,
            note=note,
        )
        _append_csv(
            args.log,
            agent=dir_b,
            mode="gauntlet_paired_b",
            games_per=args.games,
            seed_base=args.seed_base,
            res=res_b,
            elapsed=elapsed,
            note=note,
        )
        print(f"\nelapsed {elapsed:.1f}s  log={args.log}")
        bad = (
            res_a.total.errors
            or res_b.total.errors
            or res_a.total.invalid
            or res_b.total.invalid
        )
        return 1 if bad else 0

    dir_c = os.path.abspath(args.agent)
    name = args.label or os.path.basename(dir_c)
    res = _run_panel(
        make=make,
        h2h=h2h,
        agent_dir=dir_c,
        agent_name=name,
        panel=panel,
        games=args.games,
        seed_base=args.seed_base,
        quiet=args.quiet,
    )
    elapsed = time.time() - t0
    _print_agent_summary(res)
    _append_csv(
        args.log,
        agent=dir_c,
        mode="gauntlet_single",
        games_per=args.games,
        seed_base=args.seed_base,
        res=res,
        elapsed=elapsed,
        note=args.note,
    )
    print(f"\nelapsed {elapsed:.1f}s  log={args.log}")
    return 1 if (res.total.errors or res.total.invalid) else 0


if __name__ == "__main__":
    raise SystemExit(main())
