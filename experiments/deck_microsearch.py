"""Deck micro-search: legal variants vs Boss's Orders baseline, N>=50 paired A/B.

Copies agents/search into a temp variant dir, runs scripts/paired_ab.py vs
agents/search (baseline deck), restores nothing on baseline (variant is temp).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
AGENT = os.path.join(ROOT, "agents", "search")
BASE = os.path.join(AGENT, "deck.csv")
BACKUP = os.path.join(ROOT, "experiments", "deck_boss_baseline.csv")
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
GAMES = 50


def load(path: str) -> list[int]:
    with open(path, encoding="utf-8") as f:
        return [int(x) for x in f.read().split() if x.strip()]


def save(path: str, cards: list[int]) -> None:
    assert len(cards) == 60
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(str(c) for c in cards) + "\n")


def rebuild(base: list[int], remove_map: dict[int, int], add_ids: list[int]) -> list[int]:
    need = dict(remove_map)
    out: list[int] = []
    for c in base:
        if need.get(c, 0) > 0:
            need[c] -= 1
            continue
        out.append(c)
    if any(v != 0 for v in need.values()):
        raise RuntimeError(f"could not remove {need}")
    out.extend(add_ids)
    if len(out) != 60:
        raise RuntimeError(f"size {len(out)}")
    cnt = Counter(out)
    basic_energy = {3}
    for cid, n in cnt.items():
        if cid in basic_energy:
            continue
        if n > 4:
            raise RuntimeError(f"4-of violated {cid}:{n}")
    if cnt.get(1158, 0) > 1:
        raise RuntimeError("ACE SPEC")
    if not any(c in (721, 722) for c in out):
        raise RuntimeError("no basics")
    return out


def main() -> int:
    # Ensure baseline deck matches Boss's Orders backup
    shutil.copy2(BACKUP, BASE)
    base = load(BACKUP)
    print("base", Counter(base), flush=True)
    # Promising small variants (prior N=20 losers kept only if cheap to recheck)
    variants = {
        "ub1": rebuild(base, {3: 1}, [1121]),  # +1 Ultra Ball
        "ns1": rebuild(base, {3: 1}, [1097]),  # +1 Night Stretcher
        "boss3": rebuild(base, {3: 1}, [1182]),  # Boss 2→3
        "lillie3_energy": rebuild(base, {1227: 1}, [3]),  # Lillie 4→3 +energy
        "cyrano1_energy": rebuild(base, {1205: 1}, [3]),  # Cyrano 2→1 +energy
    }

    results: list[tuple[str, str]] = []
    try:
        for name, cards in variants.items():
            print(f"\n=== VARIANT {name} {Counter(cards)} ===", flush=True)
            with tempfile.TemporaryDirectory(prefix=f"deck_{name}_") as tmp:
                vdir = os.path.join(tmp, "agent")
                shutil.copytree(
                    AGENT,
                    vdir,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
                )
                save(os.path.join(vdir, "deck.csv"), cards)
                err_log = os.path.join(ROOT, "experiments", f"deck_{name}_stderr.txt")
                with open(err_log, "w", encoding="utf-8") as errf:
                    r = subprocess.run(
                        [
                            PY,
                            "scripts/paired_ab.py",
                            "--agent-a",
                            "agents/search",
                            "--agent-b",
                            vdir,
                            "--opponent",
                            "first",
                            "--games",
                            str(GAMES),
                            "--swap",
                            "--seed-base",
                            "7000",
                            "--label-a",
                            "boss",
                            "--label-b",
                            name,
                        ],
                        cwd=ROOT,
                        stdout=subprocess.PIPE,
                        stderr=errf,
                        text=True,
                    )
                # Prefer stdout; OpenSpiel dumps noise on stderr.
                out_lines = [ln for ln in (r.stdout or "").splitlines() if ln.strip()]
                summary_idx = next(
                    (i for i, ln in enumerate(out_lines) if "Paired A/B Summary" in ln),
                    max(0, len(out_lines) - 15),
                )
                tail = out_lines[max(0, summary_idx - 2) :]
                print("\n".join(tail) if tail else "(no summary captured)", flush=True)
                if r.returncode not in (0, 1):
                    print(f"returncode={r.returncode}; see {err_log}", flush=True)
                hint = next((ln for ln in out_lines if "adopt_hint:" in ln), "adopt_hint: ?")
                delta = next((ln for ln in out_lines if "delta(B-A):" in ln), "delta: ?")
                wr_lines = [ln for ln in out_lines if "W/D/L" in ln]
                results.append((name, f"{hint} | {delta} | {wr_lines}"))
                # Adopt only if clearly better
                if "ADOPT_CANDIDATE" in hint:
                    print(f"*** CANDIDATE {name} — keeping deck for manual confirm ***", flush=True)
                    save(os.path.join(ROOT, "experiments", f"deck_candidate_{name}.csv"), cards)
    finally:
        shutil.copy2(BACKUP, BASE)
        print("\n=== RESTORED baseline Boss deck on agents/search ===", flush=True)

    print("\nRESULTS:")
    for row in results:
        print(row[0], "=>", row[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
