"""Mine local policy mistakes against a stronger teacher.

This is deliberately local: Kaggle's remote ladder does not return per-game
``az_diag`` files, and it cannot inspect other competitors' games.  The
candidate is played against the teacher while each candidate decision is
replayed through the teacher on the same observation.

Rows contain the encoded state, padded legal actions, teacher policy/action,
candidate action, disagreement flag, and the eventual candidate outcome.  The
default output keeps every disagreement plus all decisions from lost games,
which makes it directly usable by ``rl/train_az.py``.

Example:
  python rl/mine_mistakes.py --games 24 --candidate agents/az \
      --teacher agents/az_netoff --out rl/data/mistakes.npz
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any

import numpy as np


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(ROOT, "scripts") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
if os.path.join(ROOT, "agents", "az") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "agents", "az"))
if os.path.join(ROOT, "sample_submission", "sample_submission") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "sample_submission", "sample_submission"))


def _singleton_actions(select: Any) -> list[list[int]]:
    if select is None or not select.option:
        return []
    if select.maxCount == 1 and select.minCount <= 1:
        return [[i] for i in range(len(select.option))]
    return []


def _idx(choice: Any, legal: list[list[int]]) -> int:
    if isinstance(choice, list) and len(choice) == 1:
        try:
            return legal.index(choice)
        except ValueError:
            pass
    return 0


def _one_hot(n: int, i: int, width: int) -> np.ndarray:
    out = np.zeros(width, dtype=np.float32)
    if n:
        out[min(max(i, 0), n - 1)] = 1.0
    return out


def _load_agents(candidate_dir: str, teacher_dir: str):
    import h2h

    # h2h isolates the az sibling modules between loads, which matters because
    # both snapshots use bare imports such as ``net`` and ``heuristics``.
    teacher = h2h.load_agent(os.path.abspath(teacher_dir))
    candidate = h2h.load_agent(os.path.abspath(candidate_dir))
    return candidate, teacher, h2h._read_deck(os.path.abspath(candidate_dir)), h2h._read_deck(
        os.path.abspath(teacher_dir)
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=24)
    ap.add_argument("--candidate", default=os.path.join(ROOT, "agents", "az"))
    ap.add_argument("--teacher", default=os.path.join(ROOT, "agents", "az_netoff"))
    ap.add_argument("--out", default=os.path.join(ROOT, "rl", "data", "mistakes.npz"))
    ap.add_argument("--seed-base", type=int, default=9100)
    ap.add_argument("--keep-all", action="store_true", help="Keep wins too, not only disagreements/loss rows")
    ap.add_argument("--budget-cap", type=float, default=None)
    args = ap.parse_args()
    if args.budget_cap is not None:
        os.environ["CABT_BUDGET_CAP"] = str(args.budget_cap)

    from kaggle_environments import make
    from cg.api import to_observation_class
    from encode import encode_action, encode_state

    candidate, teacher, candidate_deck, teacher_deck = _load_agents(args.candidate, args.teacher)
    max_a, action_dim = 32, 24
    rows: list[dict[str, Any]] = []
    games = []
    t0 = time.time()

    for game_id in range(args.games):
        random.seed(args.seed_base + game_id)
        candidate_is_p0 = game_id % 2 == 0
        candidate_rows: list[dict[str, Any]] = []

        def candidate_probe(obs):
            if obs.get("select") is None:
                return list(candidate_deck)
            choice = candidate(obs)
            select = obs.get("select")
            legal = _singleton_actions(select)
            if not legal:
                return choice
            try:
                o = to_observation_class(obs)
                if o.current is None or o.select is None:
                    return choice
                teacher_choice = teacher(obs)
                c_i = _idx(choice, legal)
                t_i = _idx(teacher_choice, legal)
                avecs = [encode_action(o.select, o.current, a, 0.05) for a in legal]
                pad = np.zeros((max_a, action_dim), dtype=np.float32)
                mask = np.zeros((max_a,), dtype=np.float32)
                n = min(len(avecs), max_a)
                for j in range(n):
                    pad[j] = np.asarray(avecs[j], dtype=np.float32)
                    mask[j] = 1.0
                candidate_rows.append(
                    {
                        "state": np.asarray(encode_state(o.current), dtype=np.float32),
                        "actions": pad,
                        "mask": mask,
                        "teacher_idx": t_i,
                        "teacher_pi": _one_hot(n, t_i, max_a),
                        "candidate_idx": c_i,
                        "disagreement": int(c_i != t_i),
                    }
                )
            except Exception:
                # A malformed/non-singleton observation should never stop a game.
                pass
            return choice

        def teacher_player(obs):
            if obs.get("select") is None:
                return list(teacher_deck)
            return teacher(obs)

        env = make("cabt", debug=False)
        steps = env.run([candidate_probe, teacher_player] if candidate_is_p0 else [teacher_player, candidate_probe])
        last = steps[-1]
        seat = 0 if candidate_is_p0 else 1
        reward = last[seat].get("reward")
        outcome = 1.0 if reward and reward > 0 else (-1.0 if reward and reward < 0 else 0.0)
        disagreements = sum(r["disagreement"] for r in candidate_rows)
        for row in candidate_rows:
            row["outcome"] = outcome
            row["game_id"] = game_id
        kept = [
            r for r in candidate_rows
            if args.keep_all or r["disagreement"] or outcome < 0
        ]
        rows.extend(kept)
        games.append(
            {
                "game_id": game_id,
                "outcome": outcome,
                "candidate_is_p0": candidate_is_p0,
                "decisions": len(candidate_rows),
                "disagreements": disagreements,
                "kept": len(kept),
            }
        )
        print(
            f"game {game_id + 1}/{args.games} outcome={outcome:+.0f} "
            f"decisions={len(candidate_rows)} disagreements={disagreements} kept={len(kept)}",
            flush=True,
        )

    if not rows:
        print("FAIL: no mistake rows collected")
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    payload = {
        "states": np.stack([r["state"] for r in rows]),
        "actions": np.stack([r["actions"] for r in rows]),
        "masks": np.stack([r["mask"] for r in rows]),
        "teacher_idx": np.asarray([r["teacher_idx"] for r in rows], dtype=np.int64),
        "teacher_pi": np.stack([r["teacher_pi"] for r in rows]),
        "outcomes": np.asarray([r["outcome"] for r in rows], dtype=np.float32),
        "candidate_idx": np.asarray([r["candidate_idx"] for r in rows], dtype=np.int64),
        "disagreement": np.asarray([r["disagreement"] for r in rows], dtype=np.int8),
        "game_id": np.asarray([r["game_id"] for r in rows], dtype=np.int64),
        "meta": json.dumps(
            {
                "candidate": os.path.abspath(args.candidate),
                "teacher": os.path.abspath(args.teacher),
                "games": args.games,
                "rows": len(rows),
                "kept_disagreements": int(sum(r["disagreement"] for r in rows)),
                "loss_games": int(sum(g["outcome"] < 0 for g in games)),
                "games_detail": games,
                "budget_cap": os.environ.get("CABT_BUDGET_CAP"),
                "wall_s": time.time() - t0,
            }
        ),
    }
    np.savez_compressed(args.out, **payload)
    print(f"wrote {args.out} rows={len(rows)} loss_games={sum(g['outcome'] < 0 for g in games)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
