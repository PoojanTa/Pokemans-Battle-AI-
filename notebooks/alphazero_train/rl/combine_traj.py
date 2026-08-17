"""Combine trajectory npz files with optional heur downsample for soft-π mix.

Example:
  python rl/combine_traj.py --soft rl/data/traj_mcts_v2.npz,rl/data/traj_mcts_v3.npz \\
    --heur rl/data/traj_heur_v2.npz --heur-max 6000 --out rl/data/traj_combined_v3.npz
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


KEYS = ("states", "actions", "masks", "teacher_idx", "teacher_pi", "outcomes")


def _load(path: str) -> dict:
    d = np.load(path, allow_pickle=True)
    out = {k: d[k] for k in KEYS if k in d.files}
    if "teacher_pi" not in out:
        n, max_a = out["states"].shape[0], out["masks"].shape[1]
        pi = np.zeros((n, max_a), dtype=np.float32)
        idx = out["teacher_idx"].astype(np.int64).clip(0, max_a - 1)
        pi[np.arange(n), idx] = 1.0
        out["teacher_pi"] = pi
    meta = {}
    if "meta" in d.files:
        try:
            meta = json.loads(str(d["meta"]))
        except Exception:
            meta = {"raw": str(d["meta"])}
    return out, meta


def _soft_hits(pi: np.ndarray, masks: np.ndarray) -> int:
    """Count rows where teacher_pi is not a pure one-hot (entropy > ~0)."""
    # legal mass
    m = masks > 0.5
    # one-hot if max≈1 and sum≈1
    mx = (pi * m).max(axis=1)
    sm = (pi * m).sum(axis=1)
    # soft if not essentially one-hot
    onehot = (mx > 0.99) & (sm > 0.99) & (sm < 1.01)
    return int((~onehot & (sm > 1e-6)).sum())


def _concat(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in KEYS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--soft", required=True, help="comma soft-mcts traj paths")
    ap.add_argument("--heur", default="", help="comma heur traj paths")
    ap.add_argument("--heur-max", type=int, default=6000, help="cap heur rows (0=keep all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    soft_paths = [p.strip() for p in args.soft.split(",") if p.strip()]
    heur_paths = [p.strip() for p in args.heur.split(",") if p.strip()] if args.heur else []

    soft_parts = []
    soft_meta = []
    for p in soft_paths:
        d, m = _load(p)
        soft_parts.append(d)
        soft_meta.append({"path": p, **m})
        print(f"soft {p}: rows={d['states'].shape[0]} soft_hits~{_soft_hits(d['teacher_pi'], d['masks'])}")

    heur_parts = []
    heur_meta = []
    for p in heur_paths:
        d, m = _load(p)
        n = d["states"].shape[0]
        if args.heur_max > 0 and n > args.heur_max:
            idx = rng.choice(n, size=args.heur_max, replace=False)
            idx.sort()
            d = {k: d[k][idx] for k in KEYS}
            print(f"heur {p}: subsampled {n} -> {args.heur_max}")
        else:
            print(f"heur {p}: rows={n}")
        heur_parts.append(d)
        heur_meta.append({"path": p, **m, "kept": int(d["states"].shape[0])})

    parts = soft_parts + heur_parts
    assert parts, "no data"
    combined = _concat(parts)
    # shuffle
    n = combined["states"].shape[0]
    perm = rng.permutation(n)
    combined = {k: combined[k][perm] for k in KEYS}
    soft_n = sum(p["states"].shape[0] for p in soft_parts)
    heur_n = sum(p["states"].shape[0] for p in heur_parts)
    sh = _soft_hits(combined["teacher_pi"], combined["masks"])
    meta = {
        "soft_paths": soft_meta,
        "heur_paths": heur_meta,
        "rows": int(n),
        "soft_source_rows": int(soft_n),
        "heur_source_rows": int(heur_n),
        "soft_source_frac": soft_n / max(n, 1),
        "soft_pi_rows_est": int(sh),
        "soft_pi_frac_est": sh / max(n, 1),
        "heur_max": args.heur_max,
        "seed": args.seed,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    np.savez_compressed(args.out, **combined, meta=json.dumps(meta))
    print(
        f"wrote {args.out} rows={n} soft_src={soft_n} ({100*soft_n/n:.1f}%) "
        f"heur_src={heur_n} soft_pi_est={sh} ({100*sh/n:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
