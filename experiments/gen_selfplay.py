"""
W3 self-play feature dump (SESSION_REPORT §6.3).

Runs agents/v3 against the gauntlet panel. At each of our decision points,
records a leaf-feature row; after the game ends, labels every row with the
episode result (+1 win / -1 loss). Output: experiments/selfplay.csv
(and selfplay.parquet if pyarrow is available).

Examples:
  $env:CABT_BUDGET_CAP='0.15'
  python experiments/gen_selfplay.py --games 80 --fast
  python experiments/gen_selfplay.py --games 200
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
from typing import Any

FEATURE_NAMES = [
    "d_prizes",  # my prizes remaining - opp
    "d_damage",  # total damage on board (us - them)
    "d_energy",  # energy attached in play (us - them)
    "d_bench",
    "d_hand",
    "d_deck",
    "d_active_hp_frac",
    "d_best_attacker",
    "holds_key",
    "to_move",
    "turn_index",
]


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _ensure_paths() -> None:
    root = _repo_root()
    scripts = os.path.join(root, "scripts")
    for p in (root, scripts):
        if p not in sys.path:
            sys.path.insert(0, p)


def _side_totals(player, attacker_quality_fn) -> dict[str, float]:
    prizes = len(player.prize) if player.prize is not None else 6
    damage = 0.0
    energy = 0.0
    best_q = 0.0
    active = player.active[0] if player.active and player.active[0] is not None else None
    if active is not None:
        damage += max(0, active.maxHp - active.hp)
        energy += len(active.energies) if active.energies else 0
        best_q = max(best_q, float(attacker_quality_fn(active.id)))
    for p in player.bench or []:
        damage += max(0, p.maxHp - p.hp)
        energy += len(p.energies) if p.energies else 0
        best_q = max(best_q, float(attacker_quality_fn(p.id)))
    if player.hand is not None:
        hand_n = float(len(player.hand))
    else:
        hand_n = float(player.handCount or 0)
    active_hp_frac = 0.0
    if active is not None and active.maxHp > 0:
        active_hp_frac = float(active.hp) / float(active.maxHp)
    return {
        "prizes": float(prizes),
        "damage": damage,
        "energy": energy,
        "bench": float(len(player.bench or [])),
        "hand": hand_n,
        "deck": float(player.deckCount or 0),
        "active_hp_frac": active_hp_frac,
        "best_attacker": best_q,
    }


def extract_features(mod, state, root_player: int) -> dict[str, float]:
    """Leaf features as (us − them) differences from root_player's perspective."""
    me = state.players[root_player]
    opp = state.players[1 - root_player]
    aq = mod._attacker_quality
    a = _side_totals(me, aq)
    b = _side_totals(opp, aq)
    # holds_key_piece uses deck profile + hand; temporarily set yourIndex if needed
    # by using hand ids from `me` directly.
    holds = 0.0
    best = getattr(mod, "_DECK_BEST_RANK", 0.0) or 0.0
    if best > 0:
        thr = best * 0.75
        hand_ids = [c.id for c in (me.hand or [])]
        holds = 1.0 if any(mod._deck_rank(h) >= thr for h in hand_ids) else 0.0
    to_move = 1.0 if int(state.yourIndex) == int(root_player) else 0.0
    return {
        "d_prizes": a["prizes"] - b["prizes"],
        "d_damage": a["damage"] - b["damage"],
        "d_energy": a["energy"] - b["energy"],
        "d_bench": a["bench"] - b["bench"],
        "d_hand": a["hand"] - b["hand"],
        "d_deck": a["deck"] - b["deck"],
        "d_active_hp_frac": a["active_hp_frac"] - b["active_hp_frac"],
        "d_best_attacker": a["best_attacker"] - b["best_attacker"],
        "holds_key": holds,
        "to_move": to_move,
        "turn_index": float(getattr(state, "turn", 0) or 0),
    }


def _wrap_logging_agent(inner_fn, mod, buffer: list[dict[str, Any]], seat_holder: dict):
    """Wrap agent; dump a feature row at every decision with a live state."""

    def wrapper(obs):
        if obs.get("select") is None:
            return inner_fn(obs)
        try:
            from cg.api import to_observation_class

            o = to_observation_class(obs)
            if o.current is not None and o.select is not None:
                # Agent-local obs always has yourIndex = "us"; do not use
                # global seat (that only matters for reward attribution).
                root = int(o.current.yourIndex)
                feats = extract_features(mod, o.current, root)
                buffer.append(feats)
        except Exception:
            pass
        return inner_fn(obs)

    wrapper.__name__ = getattr(inner_fn, "__name__", "logged_agent")
    return wrapper


def _load_mod(agent_dir: str):
    import importlib.util

    agent_dir = os.path.abspath(agent_dir)
    main_py = os.path.join(agent_dir, "main.py")
    # Ensure cg is importable (same as h2h).
    for root in (
        agent_dir,
        os.path.join(_repo_root(), "sample_submission", "sample_submission"),
    ):
        if os.path.isdir(os.path.join(root, "cg")) and root not in sys.path:
            sys.path.insert(0, root)
            break
    safe = "".join(ch if ch.isalnum() else "_" for ch in agent_dir)[-60:]
    name = f"selfplay_{safe}"
    spec = importlib.util.spec_from_file_location(name, main_py)
    if spec is None or spec.loader is None:
        raise ImportError(main_py)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    _ensure_paths()
    import h2h
    import gauntlet as gauntlet_mod

    DEFAULT_PANEL = gauntlet_mod.DEFAULT_PANEL

    ap = argparse.ArgumentParser(description="W3 self-play leaf feature dump")
    ap.add_argument("--agent", default="agents/v3")
    ap.add_argument("--games", type=int, default=80, help="games per opponent")
    ap.add_argument("--seed-base", type=int, default=20260803)
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--fast",
        action="store_true",
        help="1 determinization + tiny budget for faster collection",
    )
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    root = _repo_root()
    agent_dir = args.agent if os.path.isabs(args.agent) else os.path.join(root, args.agent)
    out_csv = args.out or os.path.join(root, "experiments", "selfplay.csv")

    if args.fast:
        os.environ.setdefault("CABT_BUDGET_CAP", "0.08")

    mod = _load_mod(agent_dir)
    if args.fast and hasattr(mod, "_SEARCH_DETERMINIZATIONS"):
        mod._SEARCH_DETERMINIZATIONS = 1
        if hasattr(mod, "_SEARCH_BRANCH"):
            mod._SEARCH_BRANCH = 3

    deck = h2h._read_deck(agent_dir)
    if hasattr(mod, "_OUR_DECK"):
        mod._OUR_DECK = list(deck)
    if hasattr(mod, "_profile_deck"):
        try:
            mod._profile_deck(list(deck))
        except Exception:
            pass

    seat_holder: dict[str, int] = {}
    game_buffer: list[dict[str, Any]] = []

    def raw_agent(obs):
        if obs.get("select") is None:
            return list(deck)
        return mod.agent(obs)

    logged = _wrap_logging_agent(raw_agent, mod, game_buffer, seat_holder)

    from kaggle_environments import make

    panel = list(DEFAULT_PANEL)
    all_rows: list[dict[str, Any]] = []
    t0 = time.time()
    games_done = 0
    wins = losses = draws = errs = 0

    for opp_i, (label, opp_rel) in enumerate(panel):
        opp_dir = opp_rel if os.path.isabs(opp_rel) else os.path.join(root, opp_rel)
        opp_fn = h2h.load_agent(opp_dir)
        for g in range(args.games):
            seed = args.seed_base + opp_i * 10_000 + g
            random.seed(seed)
            agent_is_p0 = (g % 2 == 0)
            seat_holder["root_player"] = 0 if agent_is_p0 else 1
            game_buffer.clear()
            env = make("cabt", debug=True)
            agents = [logged, opp_fn] if agent_is_p0 else [opp_fn, logged]
            try:
                steps = env.run(agents)
                last = steps[-1]
                if agent_is_p0:
                    ra, rb = last[0]["reward"], last[1]["reward"]
                    status = last[0].get("status")
                else:
                    ra, rb = last[1]["reward"], last[0]["reward"]
                    status = last[1].get("status")
            except Exception as e:
                errs += 1
                if not args.quiet:
                    print(f"[{label} {g+1}] ERROR {e}", flush=True)
                games_done += 1
                continue

            if status == "INVALID" or ra is None or rb is None:
                errs += 1
                label_y = None
                res = "error"
            elif ra > rb:
                wins += 1
                label_y = 1
                res = "win"
            elif rb > ra:
                losses += 1
                label_y = -1
                res = "loss"
            else:
                draws += 1
                label_y = 0
                res = "draw"

            if label_y is not None and label_y != 0:
                for feats in game_buffer:
                    row = dict(feats)
                    row["y"] = label_y
                    row["opp"] = label
                    row["seed"] = seed
                    row["seat"] = seat_holder["root_player"]
                    all_rows.append(row)

            games_done += 1
            if not args.quiet and (games_done % 10 == 0 or g == args.games - 1):
                elapsed = time.time() - t0
                print(
                    f"[{games_done}/{args.games * len(panel)}] {label} g={g+1} "
                    f"{res} rows={len(all_rows)} W/L/D={wins}/{losses}/{draws} "
                    f"err={errs} {elapsed:.0f}s",
                    flush=True,
                )

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    fieldnames = FEATURE_NAMES + ["y", "opp", "seed", "seat"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in all_rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})

    # Optional parquet (no pandas dependency).
    out_pq = os.path.splitext(out_csv)[0] + ".parquet"
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        arrays = {k: [r.get(k) for r in all_rows] for k in fieldnames}
        table = pa.table(arrays)
        pq.write_table(table, out_pq)
        print(f"wrote {out_pq}", flush=True)
    except Exception as e:
        print(f"parquet skipped: {e}", flush=True)

    elapsed = time.time() - t0
    print(
        f"DONE games={games_done} rows={len(all_rows)} "
        f"W/L/D={wins}/{losses}/{draws} err={errs} "
        f"csv={out_csv} elapsed={elapsed:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
