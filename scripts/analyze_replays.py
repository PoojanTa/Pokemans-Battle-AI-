"""Information-safe Phase A replay analyzer for CABT gameplay replays.

This parser intentionally ignores each step's ``visualize`` payload.  That
payload contains full simulator state and is not an observation available to
an agent.  Only the selecting player's observation, legal options, public
logs, and recorded action are used.
"""
from __future__ import annotations

import csv
import glob
import json
import os
from collections import Counter, defaultdict


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUR_DIR = os.path.join(ROOT, "Replay Logs", "Our Agent")
TOP_DIR = os.path.join(ROOT, "Replay Logs", "Top 10 Agent Replay", "2")
OUT_DIR = os.path.join(ROOT, "experiments", "hybrid_cabt")

# cg.api OptionType values observed in the official replay schema.
OPTION_NAMES = {
    1: "CARD", 2: "NUMBER", 3: "CARD", 7: "PLAY", 8: "ATTACH",
    9: "EVOLVE", 10: "ABILITY", 12: "RETREAT", 13: "ATTACK",
    14: "END", 15: "PASS",
}
CONTEXT_NAMES = {
    0: "MAIN", 1: "TO_HAND", 4: "SWITCH", 7: "EFFECT",
    21: "LOOKING", 22: "DISCARD", 41: "IS_FIRST", 42: "IS_FIRST",
    43: "IS_FIRST",
}


def load_game(path):
    with open(path, encoding="utf-8") as f:
        value = json.load(f)
    return value if isinstance(value, dict) and isinstance(value.get("steps"), list) else None


def player_index(game, name="Poojan"):
    names = [a.get("Name") for a in game.get("info", {}).get("Agents", [])]
    return names.index(name) if name in names else 0


def pokemon_ids(player):
    return [
        p.get("id") for p in (player.get("active", []) + player.get("bench", []))
        if isinstance(p, dict) and p.get("id") is not None
    ]


def state_features(current, me):
    if not isinstance(current, dict):
        return {}
    players = current.get("players", [])
    if not players or me >= len(players):
        return {}
    mine = players[me] or {}
    opp = players[1 - me] if len(players) > 1 else {}
    active = (mine.get("active") or [None])[0] or {}
    op_active = (opp.get("active") or [None])[0] or {}
    return {
        "turn": current.get("turn", -1),
        "my_prizes": len(mine.get("prize") or []),
        "op_prizes": len(opp.get("prize") or []),
        "my_hand_count": len(mine.get("hand") or []) if mine.get("hand") is not None else mine.get("handCount", -1),
        "op_hand_count": mine.get("opponentHandCount", opp.get("handCount", -1)),
        "my_deck_count": mine.get("deckCount", -1),
        "op_deck_count": opp.get("deckCount", -1),
        "my_bench_count": sum(x is not None for x in (mine.get("bench") or [])),
        "op_bench_count": sum(x is not None for x in (opp.get("bench") or [])),
        "active_id": active.get("id", -1),
        "active_hp": active.get("hp", -1),
        "active_energy": len(active.get("energyCards") or active.get("energies") or []),
        "op_active_id": op_active.get("id", -1),
        "op_active_hp": op_active.get("hp", -1),
        "op_active_energy": len(op_active.get("energyCards") or op_active.get("energies") or []),
        "stadium_id": ((current.get("stadium") or [{}])[0] or {}).get("id", -1),
    }


def option_kind(option):
    return OPTION_NAMES.get(option.get("type"), f"TYPE_{option.get('type', -1)}")


def parse_game(path, source):
    game = load_game(path)
    if not game:
        return [], None
    me = player_index(game)
    rewards = game.get("rewards") or []
    result = "win" if me < len(rewards) and rewards[me] > 0 else "loss" if me < len(rewards) and rewards[me] < 0 else "draw"
    rows = []
    steps = game["steps"]
    for si, frame in enumerate(steps):
        if not isinstance(frame, list) or me >= len(frame):
            continue
        rec = frame[me] or {}
        obs = rec.get("observation") or {}
        current = obs.get("current")
        select = obs.get("select")
        if not isinstance(current, dict) or not isinstance(select, dict):
            continue
        if current.get("yourIndex", me) != me:
            continue
        options = select.get("option") or []
        action = rec.get("action") or []
        kinds = [option_kind(x) for x in options]
        chosen = [kinds[i] for i in action if isinstance(i, int) and 0 <= i < len(kinds)]
        feat = state_features(current, me)
        # Effects can emit several continuation frames before the prize count
        # changes.  Look ahead through the recorded observation stream, never
        # through visualize/full-state data.
        nxt = None
        for lookahead in range(si + 1, min(len(steps), si + 12)):
            if isinstance(steps[lookahead], list) and me < len(steps[lookahead]):
                candidate = (steps[lookahead][me] or {}).get("observation", {}).get("current")
                if isinstance(candidate, dict):
                    nxt = candidate
                    if state_features(candidate, me).get("op_prizes") != feat.get("op_prizes"):
                        break
        next_feat = state_features(nxt, me) if isinstance(nxt, dict) else {}
        attack_available = "ATTACK" in kinds
        attack_taken = "ATTACK" in chosen
        ko_after = bool(attack_taken and next_feat and next_feat.get("op_prizes", feat["op_prizes"]) > feat["op_prizes"])
        rows.append({
            "source": source, "game_id": game.get("info", {}).get("EpisodeId", os.path.basename(path)),
            "file": os.path.relpath(path, ROOT), "game_result": result, "step": si,
            "context": CONTEXT_NAMES.get(select.get("context"), str(select.get("context", -1))),
            "option_count": len(options), "action_count": len(action),
            "chosen_kinds": "|".join(chosen) if chosen else "NONE",
            "available_kinds": "|".join(sorted(set(kinds))),
            "attack_available": int(attack_available), "attack_taken": int(attack_taken),
            "attack_declined": int(attack_available and not attack_taken),
            "ko_after_attack": int(ko_after),
            "my_prizes": feat.get("my_prizes", -1), "op_prizes": feat.get("op_prizes", -1),
            "my_hand_count": feat.get("my_hand_count", -1), "op_hand_count": feat.get("op_hand_count", -1),
            "my_deck_count": feat.get("my_deck_count", -1), "op_deck_count": feat.get("op_deck_count", -1),
            "my_bench_count": feat.get("my_bench_count", -1), "op_bench_count": feat.get("op_bench_count", -1),
            "active_id": feat.get("active_id", -1), "active_hp": feat.get("active_hp", -1),
            "active_energy": feat.get("active_energy", -1), "op_active_id": feat.get("op_active_id", -1),
            "op_active_hp": feat.get("op_active_hp", -1), "op_active_energy": feat.get("op_active_energy", -1),
            "stadium_id": feat.get("stadium_id", -1),
        })
    return rows, {"result": result, "steps": len(steps), "decisions": len(rows), "source": source}


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = list(rows[0]) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    our_games, top_games = [], []
    rows = []
    for source, directory, bucket in (("our_agent", OUR_DIR, our_games), ("top10_replay_only", TOP_DIR, top_games)):
        for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
            game = load_game(path)
            if game:
                game_rows, summary = parse_game(path, source)
                rows.extend(game_rows)
                bucket.append(summary)
    write_csv(os.path.join(OUT_DIR, "REPLAY_ANALYSIS.csv"), rows)
    ours = [r for r in rows if r["source"] == "our_agent"]
    games = {r["game_id"] for r in ours}
    result_counts = Counter(r["game_result"] for r in ours)
    context_counts = Counter(r["context"] for r in ours)
    kind_counts = Counter(k for r in ours for k in r["chosen_kinds"].split("|") if k != "NONE")
    attacks = [r for r in ours if r["attack_available"]]
    with open(os.path.join(OUT_DIR, "REPLAY_SUMMARY.txt"), "w", encoding="utf-8") as f:
        f.write(f"our_gameplay_files={len(our_games)} games_with_rows={len(games)} transitions={len(ours)}\n")
        f.write(f"results={dict(result_counts)} contexts={dict(context_counts)} chosen={dict(kind_counts)}\n")
        f.write(f"attack_available={len(attacks)} taken={sum(r['attack_taken'] for r in attacks)} declined={sum(r['attack_declined'] for r in attacks)} ko_after_attack={sum(r['ko_after_attack'] for r in attacks)}\n")
        f.write(f"top10_gameplay_files={len(top_games)} top10_decisions={sum(g['decisions'] for g in top_games)}\n")
        f.write("Note: paired list-shaped JSON files are excluded; visualize payloads are excluded for information safety.\n")


if __name__ == "__main__":
    main()
