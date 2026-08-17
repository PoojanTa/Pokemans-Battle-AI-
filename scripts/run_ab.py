"""
Properly-powered A/B: run several h2h batches in parallel, pool, apply the rule.

SESSION_REPORT.md 11.5 / 11.12: this harness needs N >= 1000 before anything is
adopted, because the battle RNG is not seedable and N = 200 batches have swung
16 pp. Running that by hand is five commands and a mental Wilson interval, which
is how N = 40 results kept getting believed. This does it in one.

Example:
  python scripts/run_ab.py --agent-a agents/v7_w6a --agent-b agents/v7 \
      --batches 5 --games 200 --seed-base 41000
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pool_h2h import wilson  # noqa: E402

_WL = re.compile(r"(\S+) wins=(\d+)\s+(\S+) wins=(\d+)")


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-a", required=True, help="challenger")
    ap.add_argument("--agent-b", required=True, help="incumbent")
    ap.add_argument("--batches", type=int, default=5)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed-base", type=int, default=41000)
    ap.add_argument("--seed-step", type=int, default=1000)
    ap.add_argument("--budget-cap", default="0.5")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    root = _repo_root()
    out_dir = args.out_dir or os.path.join(root, "experiments", "ab_runs")
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{os.path.basename(args.agent_a)}_vs_{os.path.basename(args.agent_b)}"

    env = dict(os.environ)
    env["CABT_BUDGET_CAP"] = args.budget_cap
    env["PYTHONIOENCODING"] = "utf-8"

    procs = []
    print(f"launching {args.batches} x {args.games} games "
          f"({args.batches * args.games} total), budget cap {args.budget_cap}")
    for i in range(args.batches):
        seed = args.seed_base + i * args.seed_step
        log = os.path.join(out_dir, f"{tag}_seed{seed}.log")
        cmd = [
            sys.executable,
            os.path.join(root, "scripts", "h2h.py"),
            "--agent-a", args.agent_a,
            "--agent-b", args.agent_b,
            "--games", str(args.games),
            "--seed-base", str(seed),
            "--quiet",
            "--label-a", "A",
            "--label-b", "B",
        ]
        fh = open(log, "w", encoding="utf-8")
        procs.append((seed, log, fh, subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=root)))
        print(f"  batch {i + 1}: seed {seed} -> {os.path.basename(log)}")

    t0 = time.time()
    for _, _, fh, p in procs:
        p.wait()
        fh.close()
    print(f"all batches finished in {time.time() - t0:.0f}s")
    print()

    tw = tl = 0
    invalid = 0
    print(f"{'seed':>8}  {'W':>5} {'L':>5} {'N':>5}   {'WR':>7}   Wilson95")
    for seed, log, _, _ in procs:
        with open(log, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        m = None
        for m in _WL.finditer(text):
            pass
        if m is None:
            print(f"{seed:>8}  (no result -- check {log})")
            continue
        w, l = int(m.group(2)), int(m.group(4))
        for im in re.finditer(r"invalid_[ab]=(\d+)", text):
            invalid += int(im.group(1))
        n = w + l
        lo, hi = wilson(w, n)
        print(f"{seed:>8}  {w:>5} {l:>5} {n:>5}   {w/n:>6.1%}   [{lo:.1%}, {hi:.1%}]")
        tw += w
        tl += l

    n = tw + tl
    if n == 0:
        print("no results")
        return 1
    lo, hi = wilson(tw, n)
    print("-" * 58)
    print(f"{'POOLED':>8}  {tw:>5} {tl:>5} {n:>5}   {tw/n:>6.1%}   [{lo:.1%}, {hi:.1%}]")
    print(f"INVALID across all games: {invalid}")
    print()
    print(f"A = {args.agent_a}   B = {args.agent_b}")
    print("Rule: adopt only if the Wilson 95% LOWER bound > 50%.")
    if lo > 0.5:
        print(f"  -> ADOPT A  (lower bound {lo:.1%} > 50%)")
    elif hi < 0.5:
        print(f"  -> REJECT A (upper bound {hi:.1%} < 50%)")
    else:
        print(f"  -> HOLD     (interval [{lo:.1%}, {hi:.1%}] crosses 50%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
