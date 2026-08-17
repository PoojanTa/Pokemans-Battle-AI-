"""
Verify a packaged submission the way Kaggle actually loads it.

Kaggle runs main.py through exec(), so `__file__` is undefined; agents that
touch it without a fallback crash on the eval server. This unpacks the real
tar.gz into a staging folder, execs main.py in a bare namespace with no `__file__`,
and then plays full self-play games to confirm the deck loads, no INVALID
actions occur, and the per-episode time budget is not exceeded.

On Windows, Application Control often blocks freshly-extracted native DLLs.
We therefore import `cg` from the official sample tree already on disk (same
binaries shipped in the archive) while exec'ing the packaged agent sources.

  python scripts/verify_submission.py submission/submission.tar.gz --games 4
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tarfile
import time


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", nargs="?", default=os.path.join("submission", "submission.tar.gz"))
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--opponent", default="self", help="self|first|random")
    args = ap.parse_args()

    archive = os.path.abspath(args.archive)
    if not os.path.isfile(archive):
        print(f"FAIL: no archive at {archive}")
        return 1

    prev_cwd = os.getcwd()
    prev_path = list(sys.path)
    sample_root = os.path.join(_repo_root(), "sample_submission", "sample_submission")
    sample_cg = os.path.join(sample_root, "cg")
    if not os.path.isdir(sample_cg):
        print(f"FAIL: official sample cg missing at {sample_cg}")
        return 1

    # Persistent staging under the repo (avoids Temp WDAC + TemporaryDirectory
    # cleanup recursion when the native lib stays locked on Windows).
    staging = os.path.join(_repo_root(), "submission", "_verify_staging")
    if os.path.isdir(staging):
        shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging, exist_ok=True)

    try:
        with tarfile.open(archive, "r:gz") as tar:
            names = tar.getnames()
            tar.extractall(staging)
        top = sorted({n.split("/")[0].split("\\")[0] for n in names})
        print(f"archive top-level: {top}")
        for req in ("main.py", "deck.csv", "cg"):
            if not os.path.exists(os.path.join(staging, req)):
                print(f"FAIL: missing {req}")
                return 1

        # Drop extracted cg/; import trusted sample cg instead (same content).
        shutil.rmtree(os.path.join(staging, "cg"), ignore_errors=True)
        print("using trusted sample cg/ via sys.path (Windows WDAC-safe)")

        os.chdir(staging)
        # Agent modules first, then sample root so `import cg` resolves safely.
        sys.path.insert(0, sample_root)
        sys.path.insert(0, staging)

        with open(os.path.join(staging, "main.py"), "r", encoding="utf-8") as f:
            source = f.read()

        ns: dict = {"__name__": "__main__"}
        try:
            exec(compile(source, "main.py", "exec"), ns)
        except Exception as exc:
            print(f"FAIL: exec(main.py) raised {exc!r}")
            return 1
        if "agent" not in ns:
            print("FAIL: main.py defines no agent()")
            return 1
        print("exec() with undefined __file__: OK")

        weights_path = os.path.join(staging, "policy_weights.json")
        if os.path.isfile(weights_path):
            try:
                import json
                import importlib

                w = json.load(open(weights_path, "r", encoding="utf-8"))
                if not w.get("W1") or int(w.get("trained_steps", 0)) <= 0:
                    print("FAIL: policy_weights.json present but empty/untrained")
                    return 1
                if os.path.isfile(os.path.join(staging, "net.py")):
                    net_mod = importlib.import_module("net")
                    loaded = net_mod.load_net(force=True)
                    if loaded is None:
                        print("FAIL: policy_weights.json present but load_net() returned None")
                        return 1
                print(f"weights load: OK (trained_steps={w.get('trained_steps')})")
            except Exception as exc:
                print(f"FAIL: weights check raised {exc!r}")
                return 1

        agent = ns["agent"]

        deck = agent({"select": None, "current": None, "logs": [], "search_begin_input": None})
        if not isinstance(deck, list) or len(deck) != 60 or not all(isinstance(x, int) for x in deck):
            print(f"FAIL: deck phase returned {type(deck)} len={len(deck) if hasattr(deck,'__len__') else '?'}")
            return 1
        print(f"deck phase: OK (60 ids, {len(set(deck))} distinct)")

        from kaggle_environments import make

        opp = agent if args.opponent == "self" else args.opponent
        worst_game = 0.0
        bad = 0
        for g in range(args.games):
            env = make("cabt", debug=True)
            t0 = time.time()
            steps = env.run([agent, opp])
            dt = time.time() - t0
            worst_game = max(worst_game, dt)
            last = steps[-1]
            st = [last[0].get("status"), last[1].get("status")]
            overage = [
                last[0]["observation"].get("remainingOverageTime"),
                last[1]["observation"].get("remainingOverageTime"),
            ]
            ok = "INVALID" not in st and "TIMEOUT" not in st and "ERROR" not in st
            if not ok:
                bad += 1
            print(
                f"  game {g + 1}: status={st} rewards=[{last[0]['reward']},{last[1]['reward']}] "
                f"steps={len(steps)} wall={dt:.1f}s overageLeft={overage}"
            )

        print()
        try:
            import az_diag

            print(f"[az_diag] {az_diag.compact_line()}")
            dumped = az_diag.dump(os.path.join(_repo_root(), "logs", "verify_az_diag.json"))
            if dumped:
                print(f"[az_diag] wrote {dumped}")
        except Exception as exc:
            print(f"[az_diag] unavailable: {exc!r}")
        if bad:
            print(f"FAIL: {bad}/{args.games} games had INVALID/TIMEOUT/ERROR")
            return 1
        print(f"PASS: {args.games} games, 0 INVALID/TIMEOUT/ERROR, worst episode {worst_game:.1f}s wall")
        return 0
    finally:
        os.chdir(prev_cwd)
        sys.path[:] = prev_path


if __name__ == "__main__":
    raise SystemExit(main())
