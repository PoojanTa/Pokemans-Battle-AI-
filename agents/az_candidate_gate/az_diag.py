"""Compact AlphaZero search diagnostics (no hot-loop prints by default).

Counters live in-process. A one-line summary is emitted at interpreter
teardown (default on). Verbose sampled lines require CABT_AZ_LOG=1.

Filesystem writes are best-effort: Kaggle eval may discard them.
"""
from __future__ import annotations

import atexit
import json
import os
import time
from typing import Any

_VERBOSE = os.environ.get("CABT_AZ_LOG", "").strip().lower() in ("1", "true", "yes")
_SUMMARY = os.environ.get("CABT_AZ_SUMMARY", "1").strip().lower() not in ("0", "false", "no")
_SAMPLE_N = max(1, int(os.environ.get("CABT_AZ_LOG_EVERY", "24")))

_STATS: dict[str, Any] = {
    "t0": time.time(),
    "decisions": 0,
    "ismcts_ok": 0,
    "expectimax_fb": 0,
    "heur_fb": 0,
    "root_guard": 0,
    "net_ok": 0,
    "net_fail": 0,
    "sims_sum": 0,
    "sims_n": 0,
    "sims_min": None,
    "sims_max": 0,
    "budget_exhausted": 0,
    "exceptions": 0,
    "invalid_adj": 0,
    "choice_ok": 0,
    "dumped": False,
}
_INSTALLED = False


def mark_net(ok: bool) -> None:
    if ok:
        _STATS["net_ok"] += 1
    else:
        _STATS["net_fail"] += 1


def record_search(
    *,
    path: str,
    sims: int | None = None,
    budget_s: float | None = None,
    used_s: float | None = None,
    failures: int = 0,
) -> None:
    """Record one search_choose outcome. `path` is ismcts|expectimax|heur|exception|guard."""
    s = _STATS
    s["decisions"] += 1
    if path == "ismcts":
        s["ismcts_ok"] += 1
    elif path == "expectimax":
        s["expectimax_fb"] += 1
    elif path == "heur":
        s["heur_fb"] += 1
    elif path == "guard":
        s["root_guard"] += 1
        s["ismcts_ok"] += 1  # tree ran; robust-child vetoed
    elif path == "exception":
        s["exceptions"] += 1
    if sims is not None:
        s["sims_sum"] += int(sims)
        s["sims_n"] += 1
        if s["sims_min"] is None or sims < s["sims_min"]:
            s["sims_min"] = int(sims)
        if sims > s["sims_max"]:
            s["sims_max"] = int(sims)
        if budget_s is not None and budget_s > 0.05 and (used_s or 0) >= 0.92 * budget_s:
            s["budget_exhausted"] += 1
    if failures:
        s["exceptions"] += int(failures)
    if _VERBOSE and s["decisions"] % _SAMPLE_N == 1:
        print(f"[az_diag] {compact_line()}", flush=True)


def record_invalid_adj() -> None:
    _STATS["invalid_adj"] += 1


def record_choice_ok() -> None:
    _STATS["choice_ok"] += 1


def snapshot() -> dict[str, Any]:
    s = dict(_STATS)
    n = max(int(s["sims_n"]), 1)
    s["sims_mean"] = round(s["sims_sum"] / n, 1) if s["sims_n"] else 0.0
    s["wall_s"] = round(time.time() - float(s["t0"]), 2)
    s.pop("t0", None)
    s.pop("dumped", None)
    return s


def compact_line() -> str:
    s = snapshot()
    return (
        f"dec={s['decisions']} ismcts={s['ismcts_ok']} expx={s['expectimax_fb']} "
        f"heur={s['heur_fb']} guard={s['root_guard']} "
        f"sims={s['sims_mean']}/{s['sims_min']}-{s['sims_max']} "
        f"net={s['net_ok']}/{s['net_fail']} inv_adj={s['invalid_adj']} "
        f"exc={s['exceptions']} budget_exh={s['budget_exhausted']} wall={s['wall_s']}s"
    )


def dump(path: str | None = None) -> str | None:
    payload = snapshot()
    names = []
    if path:
        names.append(path)
    names.extend(
        (
            "az_diag.json",
            os.path.join("logs", "az_diag.json"),
            "/tmp/az_diag.json",
            "/kaggle_simulations/agent/az_diag.json",
        )
    )
    text = json.dumps(payload, separators=(",", ":"))
    for cand in names:
        try:
            parent = os.path.dirname(cand)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(cand, "w", encoding="utf-8") as f:
                f.write(text)
            return cand
        except Exception:
            continue
    return None


def _atexit() -> None:
    if _STATS.get("dumped"):
        return
    if not _SUMMARY and not _VERBOSE:
        return
    if int(_STATS["decisions"]) <= 0 and int(_STATS["net_ok"]) + int(_STATS["net_fail"]) <= 0:
        return
    _STATS["dumped"] = True
    try:
        print(f"[az_diag] {compact_line()}", flush=True)
    except Exception:
        pass
    dump()


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    atexit.register(_atexit)
