"""Probe: obs keys, decisions per game, time per decision, mulligan rate."""
from __future__ import annotations

import os
import sys
import time
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import run_local_match as rlm  # noqa: E402

AGENT_DIR = os.path.join(ROOT, "agents", "search")
agent_fn = rlm.load_agent(AGENT_DIR)

stats = {"decisions": 0, "time": 0.0, "keys": None, "overage": [], "ctx": Counter(), "stype": Counter()}


def wrapped(obs):
    if stats["keys"] is None:
        stats["keys"] = sorted(obs.keys())
    if "remainingOverageTime" in obs:
        stats["overage"].append(obs["remainingOverageTime"])
    sel = obs.get("select")
    if sel is not None:
        stats["ctx"][sel.get("context")] += 1
        stats["stype"][sel.get("type")] += 1
    t0 = time.time()
    out = agent_fn(obs)
    dt = time.time() - t0
    if sel is not None:
        stats["decisions"] += 1
        stats["time"] += dt
    return out


prev = os.getcwd()
os.chdir(AGENT_DIR)
from kaggle_environments import make  # noqa: E402

N = 3
for g in range(N):
    env = make("cabt", debug=True)
    steps = env.run([wrapped, "first"])
    last = steps[-1]
    print(f"game {g}: r0={last[0]['reward']} r1={last[1]['reward']} steps={len(steps)}")
os.chdir(prev)

print()
print("obs keys:", stats["keys"])
print("overage samples:", stats["overage"][:3], "...", stats["overage"][-3:] if stats["overage"] else None)
print(f"decisions total={stats['decisions']} over {N} games -> {stats['decisions']/N:.1f}/game")
print(f"agent time total={stats['time']:.1f}s -> {stats['time']/max(stats['decisions'],1)*1000:.0f} ms/decision, {stats['time']/N:.1f}s/game")
print("select contexts:", stats["ctx"].most_common(15))
print("select types:", stats["stype"].most_common(10))
