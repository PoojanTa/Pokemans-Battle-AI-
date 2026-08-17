"""
Pool several `scripts/h2h.py` runs into one Wilson interval.

A single N=200 run only resolves about +-7 pp, and this harness's noise floor is
+-17 pp at N=60 (SESSION_REPORT.md 11.5), so batches have to be pooled before
anything is called a result. Pass the batch outputs, or W/L pairs directly.

Examples:
  python scripts/pool_h2h.py --wl 108/92 --wl 104/96
  python scripts/pool_h2h.py --file run1.txt --file run2.txt
"""

from __future__ import annotations

import argparse
import math
import re


def wilson(w: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = w / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return ((centre - margin) / denom, (centre + margin) / denom)


_WL = re.compile(r"(\w[\w.]*) wins=(\d+)\s+(\w[\w.]*) wins=(\d+)")


def parse_file(path: str) -> tuple[int, int] | None:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    m = None
    for m in _WL.finditer(text):
        pass
    if m is None:
        return None
    return (int(m.group(2)), int(m.group(4)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wl", action="append", default=[], help="W/L pair, e.g. 108/92")
    ap.add_argument("--file", action="append", default=[], help="h2h output file")
    ap.add_argument(
        "--decide",
        action="store_true",
        help="Apply the adoption rule: adopt only if the Wilson lower bound > 50%%",
    )
    args = ap.parse_args()

    batches: list[tuple[int, int]] = []
    for s in args.wl:
        w, l = s.split("/")
        batches.append((int(w), int(l)))
    for p in args.file:
        got = parse_file(p)
        if got is None:
            print(f"  (no W/L line found in {p} -- still running?)")
            continue
        batches.append(got)

    if not batches:
        print("nothing to pool")
        return 1

    print(f"{'batch':>6}  {'W':>5} {'L':>5} {'N':>5}   {'WR':>7}   Wilson95")
    tw = tl = 0
    for i, (w, l) in enumerate(batches, 1):
        n = w + l
        lo, hi = wilson(w, n)
        print(f"{i:>6}  {w:>5} {l:>5} {n:>5}   {w/n:>6.1%}   [{lo:.1%}, {hi:.1%}]")
        tw += w
        tl += l

    n = tw + tl
    lo, hi = wilson(tw, n)
    print("-" * 56)
    print(f"{'POOLED':>6}  {tw:>5} {tl:>5} {n:>5}   {tw/n:>6.1%}   [{lo:.1%}, {hi:.1%}]")

    if args.decide:
        print()
        print("Adoption rule (pre-registered before the data was seen):")
        print("  adopt   if Wilson lower bound > 50%")
        print("  hold    if the interval crosses 50%")
        print("  reject  if Wilson upper bound < 50%")
        if lo > 0.5:
            print(f"  -> ADOPT  (lower bound {lo:.1%} > 50%)")
        elif hi < 0.5:
            print(f"  -> REJECT (upper bound {hi:.1%} < 50%)")
        else:
            print(f"  -> HOLD   (interval [{lo:.1%}, {hi:.1%}] crosses 50%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
