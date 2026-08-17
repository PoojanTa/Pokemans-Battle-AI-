"""Local post-h2h / verify diagnostic summarizer.

Reads az_diag JSON dumps plus optional h2h stdout logs. Does not invent
metrics that are absent from the files.

Examples:
  python experiments/analyze_az_logs.py logs/verify_az_diag.json
  python experiments/analyze_az_logs.py --h2h-log rl/data/h2h_v4_vs_v3.log
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _print_diag(label: str, d: dict) -> None:
    print(f"== {label} ==")
    keys = [
        "decisions",
        "ismcts_ok",
        "expectimax_fb",
        "heur_fb",
        "root_guard",
        "sims_mean",
        "sims_min",
        "sims_max",
        "net_ok",
        "net_fail",
        "invalid_adj",
        "exceptions",
        "budget_exhausted",
        "wall_s",
    ]
    for k in keys:
        if k in d:
            print(f"  {k}: {d[k]}")
    n = max(int(d.get("decisions") or 0), 1)
    ism = int(d.get("ismcts_ok") or 0)
    exp = int(d.get("expectimax_fb") or 0)
    print(f"  ismcts_frac: {ism / n:.3f}")
    print(f"  expectimax_frac: {exp / n:.3f}")
    if int(d.get("invalid_adj") or 0) > 0:
        print("  WARN: invalid-adjacent choices were legalized")
    if int(d.get("net_fail") or 0) > 0 and int(d.get("net_ok") or 0) == 0:
        print("  WARN: net never loaded")
    print()


_H2H_RE = re.compile(
    r"(?P<label>\S+) wins=(?P<w>\d+).*win rate = (?P<wr>[0-9.]+%).*Wilson95=\[(?P<lo>[0-9.]+%),(?P<hi>[0-9.]+%)\]",
    re.I,
)
_VERDICT_RE = re.compile(r"verdict:\s*(.+)")
_INVALID_RE = re.compile(r"invalid_a=(?P<a>\d+)\s+invalid_b=(?P<b>\d+)")
_AZ_RE = re.compile(r"\[az_diag[^\]]*\]\s*(.+)")


def _scan_h2h(path: str) -> None:
    print(f"== h2h log {path} ==")
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    m = _INVALID_RE.search(text)
    if m:
        print(f"  invalid_a={m.group('a')} invalid_b={m.group('b')}")
    # last win-rate style line
    wr_lines = [ln for ln in text.splitlines() if "win rate" in ln.lower() and "Wilson" in ln]
    if wr_lines:
        print(f"  {wr_lines[-1].strip()}")
    else:
        print("  win-rate line: not found")
    v = _VERDICT_RE.findall(text)
    if v:
        print(f"  verdict: {v[-1].strip()}")
    az = _AZ_RE.findall(text)
    for line in az[-4:]:
        print(f"  az_diag: {line.strip()}")
    if "INVALID" in text and "invalid_a=0" not in text:
        # keep this conservative — only flag if we saw INVALID statuses
        pass
    print()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("diag_json", nargs="*", help="az_diag.json paths")
    ap.add_argument("--h2h-log", action="append", default=[], help="h2h stdout log")
    ap.add_argument(
        "--scan-dir",
        default="",
        help="Also load *.json named az_diag* under this directory",
    )
    args = ap.parse_args()

    paths = list(args.diag_json)
    scan = args.scan_dir or os.path.join(os.path.dirname(__file__), "..", "logs")
    scan = os.path.abspath(scan)
    if os.path.isdir(scan):
        for name in sorted(os.listdir(scan)):
            if "az_diag" in name and name.endswith(".json"):
                p = os.path.join(scan, name)
                if p not in paths:
                    paths.append(p)

    if not paths and not args.h2h_log:
        print("No diag JSON or h2h logs given. Pass files or write logs/az_diag.json.")
        return 1

    for p in paths:
        try:
            _print_diag(p, _load_json(p))
        except Exception as exc:
            print(f"FAIL {p}: {exc}")
            return 1
    for p in args.h2h_log:
        _scan_h2h(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
