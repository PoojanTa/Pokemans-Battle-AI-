"""
Head-to-head A/B for cabt agents: agent A plays agent B directly, seats swapped.

This is a much stronger adoption signal than "both agents vs `first`", because
the ladder score is decided by play against other real agents, not baselines.

Each agent dir supplies its own main.py + deck.csv; decks are preloaded so both
agents can run in one process regardless of cwd.

Examples:
  python scripts/h2h.py --agent-a agents/search --agent-b agents/v2 --games 40
  python scripts/h2h.py --agent-a agents/v2 --agent-b agents/v2_koraidon --games 60
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import random
import sys
import time
import traceback


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _ensure_cg_on_path(agent_dir: str) -> None:
    roots = [agent_dir, os.path.join(_repo_root(), "sample_submission", "sample_submission")]
    for root in roots:
        if os.path.isdir(os.path.join(root, "cg")):
            if root not in sys.path:
                sys.path.insert(0, root)
            return
    raise FileNotFoundError("cg/ package not found")


def _read_deck(agent_dir: str) -> list[int]:
    path = os.path.join(agent_dir, "deck.csv")
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
    if len(lines) < 60:
        raise ValueError(f"{path}: need 60 card ids, found {len(lines)}")
    return [int(x) for x in lines[:60]]


_AZ_SIBLINGS = (
    "net",
    "search_ismcts",
    "rl_prior",
    "encode",
    "heuristics",
    "belief",
    "az_diag",
)


def _stash_az_siblings(tag: str) -> None:
    """Move az sibling modules aside so a second az copy can import its own."""
    for name in _AZ_SIBLINGS:
        mod = sys.modules.get(name)
        if mod is None:
            continue
        sys.modules[f"{tag}__{name}"] = sys.modules.pop(name)


def load_agent(agent_dir: str):
    """Load main.py under a unique module name and bind its own deck.csv."""
    agent_dir = os.path.abspath(agent_dir)
    _ensure_cg_on_path(agent_dir)
    # Multi-file agents (`import belief`) need the agent dir first on sys.path.
    if agent_dir in sys.path:
        sys.path.remove(agent_dir)
    sys.path.insert(0, agent_dir)
    main_py = os.path.join(agent_dir, "main.py")
    safe = "".join(ch if ch.isalnum() else "_" for ch in agent_dir)[-70:]
    mod_name = f"h2h_agent_{safe}"
    spec = importlib.util.spec_from_file_location(mod_name, main_py)
    if spec is None or spec.loader is None:
        raise ImportError(main_py)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)

    deck = _read_deck(agent_dir)
    # Bind the deck so the agent never depends on cwd during head-to-head runs.
    if hasattr(mod, "_OUR_DECK"):
        setattr(mod, "_OUR_DECK", list(deck))
    if hasattr(mod, "_profile_deck"):
        try:
            mod._profile_deck(list(deck))
        except Exception:
            pass
    # Modular agents (agents/v8+) keep deck state on a shared `heuristics`
    # module. Only bind it when THIS agent ships heuristics.py — never when
    # loading a monolithic opponent, or we overwrite the modular agent's deck.
    heur = None
    if os.path.isfile(os.path.join(agent_dir, "heuristics.py")):
        heur = sys.modules.get("heuristics")
        if heur is not None and hasattr(heur, "_OUR_DECK"):
            setattr(heur, "_OUR_DECK", list(deck))
            if hasattr(heur, "_OUR_ENERGY_ID"):
                setattr(heur, "_OUR_ENERGY_ID", None)
            if hasattr(heur, "_profile_deck"):
                try:
                    heur._profile_deck(list(deck))
                except Exception:
                    pass

    inner = mod.agent

    def wrapper(obs):
        if obs.get("select") is None:
            return list(deck)
        # Re-sync before every act: another agent may have mutated shared state.
        if hasattr(mod, "_OUR_DECK"):
            setattr(mod, "_OUR_DECK", list(deck))
        if heur is not None and hasattr(heur, "_OUR_DECK"):
            setattr(heur, "_OUR_DECK", list(deck))
        return inner(obs)

    wrapper.__name__ = f"agent_{os.path.basename(agent_dir)}"
    # Isolate az modules so a later az snapshot (e.g. az_v3_ref) reimports
    # its own net/weights instead of sharing this agent's globals.
    _stash_az_siblings(mod_name)
    return wrapper


def _wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return ((centre - margin) / denom, (centre + margin) / denom)


def main() -> int:
    ap = argparse.ArgumentParser(description="Head-to-head cabt A/B")
    ap.add_argument("--agent-a", required=True)
    ap.add_argument("--agent-b", required=True)
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--seed-base", type=int, default=1234)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    dir_a, dir_b = os.path.abspath(args.agent_a), os.path.abspath(args.agent_b)
    a_fn = load_agent(dir_a)
    b_fn = load_agent(dir_b)

    from kaggle_environments import make

    wins_a = wins_b = draws = errs = 0
    inv_a = inv_b = 0
    t0 = time.time()

    for g in range(args.games):
        random.seed(args.seed_base + g)
        a_is_p0 = (g % 2 == 0)
        agents = [a_fn, b_fn] if a_is_p0 else [b_fn, a_fn]
        env = make("cabt", debug=True)
        try:
            steps = env.run(agents)
            last = steps[-1]
            if a_is_p0:
                ra, rb = last[0]["reward"], last[1]["reward"]
                sa, sb = last[0].get("status"), last[1].get("status")
            else:
                ra, rb = last[1]["reward"], last[0]["reward"]
                sa, sb = last[1].get("status"), last[0].get("status")
            if sa == "INVALID":
                inv_a += 1
            if sb == "INVALID":
                inv_b += 1
            if ra is None or rb is None:
                errs += 1
                res = "error"
            elif ra > rb:
                wins_a += 1
                res = args.label_a
            elif rb > ra:
                wins_b += 1
                res = args.label_b
            else:
                draws += 1
                res = "draw"
            if not args.quiet:
                print(
                    f"[{g + 1}/{args.games}] seat={'A=p0' if a_is_p0 else 'A=p1'} "
                    f"win={res} ra={ra} rb={rb} steps={len(steps)}",
                    flush=True,
                )
        except Exception as exc:
            errs += 1
            print(f"[{g + 1}/{args.games}] error: {exc}")
            traceback.print_exc()

    elapsed = time.time() - t0
    decided = wins_a + wins_b + draws
    wr_a = wins_a / decided if decided else 0.0
    lo, hi = _wilson(wins_a, decided)
    print()
    print("=== Head-to-head ===")
    print(f"{args.label_a}: {dir_a}")
    print(f"{args.label_b}: {dir_b}")
    print(f"games={args.games} decided={decided} errors={errs} invalid_a={inv_a} invalid_b={inv_b}")
    print(f"{args.label_a} wins={wins_a}  {args.label_b} wins={wins_b}  draws={draws}")
    print(f"{args.label_a} win rate = {wr_a:.1%}   Wilson95=[{lo:.1%},{hi:.1%}]")
    if lo > 0.5:
        print("verdict: A clearly stronger")
    elif hi < 0.5:
        print("verdict: B clearly stronger")
    else:
        print("verdict: inconclusive (CI crosses 50%)")
    print(f"elapsed {elapsed:.1f}s ({elapsed / max(args.games, 1):.1f}s/game)")
    # Compact post-match diagnostics from any isolated az_diag copies.
    for key, mod in list(sys.modules.items()):
        if key == "az_diag" or key.endswith("__az_diag"):
            try:
                line = mod.compact_line()
                dumped = mod.dump()
                print(f"[az_diag {key}] {line}")
                if dumped:
                    print(f"[az_diag {key}] wrote {dumped}")
            except Exception:
                pass
    return 1 if (errs or inv_a or inv_b) else 0


if __name__ == "__main__":
    raise SystemExit(main())
