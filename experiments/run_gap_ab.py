"""Sequential isolating A/B for the ~450 gap (net / v7 / heuristic)."""
from __future__ import annotations

import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
if not os.path.isfile(PY):
    PY = sys.executable

os.chdir(ROOT)
os.environ["CABT_BUDGET_CAP"] = os.environ.get("CABT_BUDGET_CAP", "1.2")
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ.setdefault("CABT_AZ_SUMMARY", "1")

JOBS = [
    {
        "name": "az_neton_vs_netoff_n32",
        "args": [
            "scripts/h2h.py",
            "--agent-a", "agents/az",
            "--agent-b", "agents/az_netoff",
            "--games", "32",
            "--label-a", "az_neton",
            "--label-b", "az_netoff",
            "--seed-base", "61000",
        ],
    },
    {
        "name": "az_vs_v7_n32",
        "args": [
            "scripts/h2h.py",
            "--agent-a", "agents/az",
            "--agent-b", "agents/v7",
            "--games", "32",
            "--label-a", "az",
            "--label-b", "v7",
            "--seed-base", "62000",
        ],
    },
    {
        "name": "az_vs_heur_n24",
        "args": [
            "scripts/h2h.py",
            "--agent-a", "agents/az",
            "--agent-b", "agents/heuristic",
            "--games", "24",
            "--label-a", "az",
            "--label-b", "heur",
            "--seed-base", "63000",
        ],
    },
    {
        "name": "az_netoff_vs_v7_n24",
        "args": [
            "scripts/h2h.py",
            "--agent-a", "agents/az_netoff",
            "--agent-b", "agents/v7",
            "--games", "24",
            "--label-a", "az_netoff",
            "--label-b", "v7",
            "--seed-base", "64000",
        ],
    },
]


def main() -> int:
    out_dir = os.path.join(ROOT, "experiments", "ab_runs")
    os.makedirs(out_dir, exist_ok=True)
    print(f"python={PY} budget_cap={os.environ['CABT_BUDGET_CAP']}", flush=True)
    rc = 0
    for job in JOBS:
        log_path = os.path.join(out_dir, f"{job['name']}.log")
        cmd = [PY, "-u", *job["args"]]
        print(f"\n=== START {job['name']} ===", flush=True)
        print(" ".join(cmd), flush=True)
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        elapsed = time.time() - t0
        print(f"=== END {job['name']} rc={proc.returncode} {elapsed:.1f}s log={log_path} ===", flush=True)
        if proc.returncode != 0:
            rc = proc.returncode
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
