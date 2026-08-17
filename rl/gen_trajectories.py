"""Generate imitation trajectories from a strong teacher (heuristic / v7 / az).

Each decision records:
  state_vec, action_vecs (legal singletons), teacher_index, teacher_pi, outcome (+1/-1)

Phase C Lite: when the teacher is search-based (agents/az), capture ISMCTS
visit-count soft targets via search_ismcts.last_visit_pi().

Examples:
  python rl/gen_trajectories.py --games 40 --out rl/data/traj.npz --fast
  python rl/gen_trajectories.py --games 200 --teacher agents/v7 --out rl/data/traj.npz
  python rl/gen_trajectories.py --games 80 --teacher agents/az --soft-mcts --out rl/data/traj_mcts.npz
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
import time
from typing import Any

import numpy as np


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _ensure_paths(agent_dir: str) -> None:
    root = _repo_root()
    sample = os.path.join(root, "sample_submission", "sample_submission")
    for p in (root, agent_dir, sample, os.path.join(root, "agents", "az")):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


def _load_agent(agent_dir: str):
    agent_dir = os.path.abspath(agent_dir)
    _ensure_paths(agent_dir)
    main_py = os.path.join(agent_dir, "main.py")
    spec = importlib.util.spec_from_file_location(f"teacher_{os.path.basename(agent_dir)}", main_py)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    # Make sibling imports resolve.
    sys.path.insert(0, agent_dir)
    spec.loader.exec_module(mod)
    return mod


def _singleton_actions(select) -> list[list[int]]:
    if select is None or not select.option:
        return []
    if select.maxCount == 1 and select.minCount <= 1:
        return [[i] for i in range(len(select.option))]
    return []


def _one_hot(n: int, i: int, max_a: int) -> np.ndarray:
    pi = np.zeros((max_a,), dtype=np.float32)
    if n > 0:
        pi[min(max(i, 0), n - 1)] = 1.0
    return pi


def _soft_pi_from_visits(visits: list[float] | None, n: int, t_i: int, max_a: int) -> np.ndarray:
    pi = np.zeros((max_a,), dtype=np.float32)
    if visits and n > 0:
        m = min(n, len(visits), max_a)
        s = float(sum(visits[:m]))
        if s > 1e-8:
            for j in range(m):
                pi[j] = float(visits[j]) / s
            return pi
    return _one_hot(n, t_i, max_a)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--teacher", default=os.path.join(_repo_root(), "agents", "heuristic"))
    ap.add_argument("--out", default=os.path.join(_repo_root(), "rl", "data", "traj.npz"))
    ap.add_argument("--fast", action="store_true", help="Tight search budget for speed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--soft-mcts",
        action="store_true",
        help="Prefer ISMCTS visit-count soft labels when teacher exposes them",
    )
    ap.add_argument(
        "--budget-cap",
        type=float,
        default=None,
        help="Override CABT_BUDGET_CAP (seconds per search)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel game workers (spawns subprocesses; each writes a shard)",
    )
    ap.add_argument(
        "--net-off",
        action="store_true",
        help="Force CABT_AZ_NET=0 for teacher (cold-start / net-off teacher)",
    )
    args = ap.parse_args()

    if args.budget_cap is not None:
        os.environ["CABT_BUDGET_CAP"] = str(args.budget_cap)
    elif args.fast:
        os.environ.setdefault("CABT_BUDGET_CAP", "0.12")
    if args.net_off:
        os.environ["CABT_AZ_NET"] = "0"

    # Parallel fan-out: parent merges shard npz files.
    if args.workers > 1:
        import subprocess

        root = _repo_root()
        py = sys.executable
        out_base = os.path.abspath(args.out)
        shard_dir = out_base + ".shards"
        os.makedirs(shard_dir, exist_ok=True)
        games_each = args.games // args.workers
        rem = args.games % args.workers
        procs = []
        shard_paths = []
        for w in range(args.workers):
            g = games_each + (1 if w < rem else 0)
            if g <= 0:
                continue
            shard = os.path.join(shard_dir, f"shard_{w:02d}.npz")
            shard_paths.append(shard)
            cmd = [
                py,
                "-u",
                os.path.join(root, "rl", "gen_trajectories.py"),
                "--games",
                str(g),
                "--teacher",
                args.teacher,
                "--out",
                shard,
                "--seed",
                str(args.seed + w * 10_000),
                "--workers",
                "1",
            ]
            if args.soft_mcts:
                cmd.append("--soft-mcts")
            if args.fast:
                cmd.append("--fast")
            if args.budget_cap is not None:
                cmd.extend(["--budget-cap", str(args.budget_cap)])
            if args.net_off:
                cmd.append("--net-off")
            print(f"spawn worker {w}: games={g} seed={args.seed + w * 10000} -> {shard}", flush=True)
            env = os.environ.copy()
            procs.append(subprocess.Popen(cmd, cwd=root, env=env))
        rc = 0
        for p in procs:
            rc = max(rc, p.wait())
        if rc != 0:
            print(f"FAIL: worker exit {rc}")
            return rc
        # Merge shards
        parts = [np.load(p, allow_pickle=True) for p in shard_paths if os.path.isfile(p)]
        if not parts:
            print("FAIL: no shards")
            return 1
        keys = ("states", "actions", "masks", "teacher_idx", "teacher_pi", "outcomes")
        merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}
        soft_hits = 0
        try:
            pi, masks = merged["teacher_pi"], merged["masks"]
            mx = (pi * (masks > 0.5)).max(axis=1)
            sm = (pi * (masks > 0.5)).sum(axis=1)
            onehot = (mx > 0.99) & (sm > 0.99) & (sm < 1.01)
            soft_hits = int((~onehot & (sm > 1e-6)).sum())
        except Exception:
            pass
        meta = {
            "games": args.games,
            "teacher": os.path.abspath(args.teacher),
            "rows": int(merged["states"].shape[0]),
            "max_a": 32,
            "action_dim": 24,
            "soft_mcts": bool(args.soft_mcts),
            "soft_hits": soft_hits,
            "budget_cap": os.environ.get("CABT_BUDGET_CAP"),
            "workers": args.workers,
            "net_off": bool(args.net_off),
        }
        os.makedirs(os.path.dirname(out_base) or ".", exist_ok=True)
        np.savez_compressed(out_base, **merged, meta=json.dumps(meta))
        print(
            f"wrote {out_base} rows={merged['states'].shape[0]} games={args.games} "
            f"soft_est={soft_hits} workers={args.workers}"
        )
        return 0

    teacher_dir = os.path.abspath(args.teacher)
    # Encoding lives in agents/az
    az_dir = os.path.join(_repo_root(), "agents", "az")
    _ensure_paths(az_dir)
    _ensure_paths(teacher_dir)

    from encode import encode_action, encode_state  # agents/az on path
    from cg.api import to_observation_class

    teacher = _load_agent(teacher_dir)
    teacher_fn = teacher.agent

    # Optional visit-pi hook (agents/az search_ismcts)
    visit_hook = None
    if args.soft_mcts:
        try:
            import search_ismcts as _sm  # type: ignore

            visit_hook = getattr(_sm, "last_visit_pi", None)
        except Exception:
            visit_hook = None

    states: list[np.ndarray] = []
    # Variable legal sets: store padded action tensors + mask + teacher idx
    max_a = 32
    action_dim = 24
    acts: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    teacher_idx: list[int] = []
    teacher_pis: list[np.ndarray] = []
    soft_hits = 0
    # Episode bookkeeping for outcome labels
    ep_ranges: list[tuple[int, int, float]] = []  # start, end, outcome

    from kaggle_environments import make

    rng = random.Random(args.seed)
    t0 = time.time()
    for g in range(args.games):
        env = make("cabt", debug=False)
        buf_start = len(states)

        def logged(obs, seat=0):
            nonlocal soft_hits
            if obs.get("select") is None:
                return teacher_fn(obs)
            try:
                o = to_observation_class(obs)
                if o.current is not None and o.select is not None:
                    legal = _singleton_actions(o.select)
                    if legal:
                        choice = teacher_fn(obs)
                        # Map teacher choice to index among legal singletons
                        t_i = 0
                        if isinstance(choice, list) and len(choice) == 1:
                            for j, a in enumerate(legal):
                                if a == choice:
                                    t_i = j
                                    break
                        svec = encode_state(o.current)
                        avecs = [encode_action(o.select, o.current, a, 0.05) for a in legal]
                        pad = np.zeros((max_a, action_dim), dtype=np.float32)
                        mask = np.zeros((max_a,), dtype=np.float32)
                        n = min(len(avecs), max_a)
                        for j in range(n):
                            pad[j] = np.asarray(avecs[j], dtype=np.float32)
                            mask[j] = 1.0
                        t_i = min(t_i, n - 1) if n else 0
                        visits = visit_hook() if callable(visit_hook) else None
                        pi = _soft_pi_from_visits(visits, n, t_i, max_a)
                        if visits and sum(visits[:n]) > 1e-8:
                            soft_hits += 1
                        states.append(np.asarray(svec, dtype=np.float32))
                        acts.append(pad)
                        masks.append(mask)
                        teacher_idx.append(int(t_i))
                        teacher_pis.append(pi)
                        return choice
            except Exception:
                pass
            return teacher_fn(obs)

        # Self-play teacher vs teacher; log player0 only for cleaner outcome.
        def p0(obs):
            return logged(obs, 0)

        def p1(obs):
            return teacher_fn(obs)

        steps = env.run([p0, p1])
        last = steps[-1]
        # reward from player0 perspective
        r0 = last[0].get("reward")
        if r0 is None:
            outcome = 0.0
        else:
            outcome = 1.0 if r0 > 0 else (-1.0 if r0 < 0 else 0.0)
        buf_end = len(states)
        ep_ranges.append((buf_start, buf_end, outcome))
        if (g + 1) % 5 == 0 or g == 0:
            print(
                f"game {g+1}/{args.games} rows={buf_end} outcome={outcome} "
                f"soft={soft_hits} wall={time.time()-t0:.1f}s",
                flush=True,
            )

    if not states:
        print("FAIL: no trajectories collected")
        return 1

    outcomes = np.zeros((len(states),), dtype=np.float32)
    for start, end, outc in ep_ranges:
        outcomes[start:end] = float(outc)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    np.savez_compressed(
        args.out,
        states=np.stack(states),
        actions=np.stack(acts),
        masks=np.stack(masks),
        teacher_idx=np.asarray(teacher_idx, dtype=np.int64),
        teacher_pi=np.stack(teacher_pis),
        outcomes=outcomes,
        meta=json.dumps(
            {
                "games": args.games,
                "teacher": teacher_dir,
                "rows": len(states),
                "max_a": max_a,
                "action_dim": action_dim,
                "soft_mcts": bool(args.soft_mcts),
                "soft_hits": soft_hits,
                "budget_cap": os.environ.get("CABT_BUDGET_CAP"),
            }
        ),
    )
    print(
        f"wrote {args.out} rows={len(states)} games={args.games} "
        f"soft_hits={soft_hits}/{len(states)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
