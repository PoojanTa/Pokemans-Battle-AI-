"""Deck build / validate helpers for cabt.

Usage:
  python experiments/deck_tools.py --validate agents/search/deck.csv
  python experiments/deck_tools.py --describe agents/search/deck.csv
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

_SAMPLE = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "sample_submission", "sample_submission")
)
sys.path.insert(0, _SAMPLE)

from cg.api import all_card_data, all_attack  # noqa: E402
from cg.game import battle_start, battle_finish  # noqa: E402

ETYPE = {0: "C", 1: "G", 2: "R", 3: "W", 4: "L", 5: "P", 6: "F", 7: "D", 8: "M", 9: "N", 10: "C"}


def read_deck(path: str) -> list[int]:
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
    return [int(x) for x in lines]


def describe(deck: list[int]) -> None:
    cards = {c.cardId: c for c in all_card_data()}
    atk = {a.attackId: a for a in all_attack()}
    cnt = Counter(deck)
    ct_groups = {0: [], 1: [], 2: [], 3: [], 4: [], 5: [], 6: []}
    for cid, n in cnt.items():
        c = cards.get(cid)
        if c is None:
            print(f"  !! unknown card id {cid} x{n}")
            continue
        ct_groups.setdefault(int(c.cardType), []).append((n, c))
    names = {0: "POKEMON", 1: "ITEM", 2: "TOOL", 3: "SUPPORTER", 4: "STADIUM", 5: "BASIC ENERGY", 6: "SPECIAL ENERGY"}
    total = 0
    for t in sorted(ct_groups):
        grp = ct_groups[t]
        if not grp:
            continue
        sub = sum(n for n, _ in grp)
        total += sub
        print(f"-- {names.get(t, t)} ({sub})")
        for n, c in sorted(grp, key=lambda x: -x[0]):
            extra = ""
            if int(c.cardType) == 0:
                best = 0
                bestc = 0
                for aid in c.attacks:
                    a = atk.get(aid)
                    if a and a.damage > best:
                        best, bestc = a.damage, len(a.energies)
                stage = "B" if c.basic else ("1" if c.stage1 else ("2" if c.stage2 else "?"))
                prize = 3 if c.megaEx else (2 if c.ex else 1)
                extra = (
                    f"  hp={c.hp} st={stage} typ={ETYPE.get(int(c.energyType))} "
                    f"rt={c.retreatCost} prize={prize} bestatk={best}/{bestc}"
                )
            ace = " [ACESPEC]" if c.aceSpec else ""
            print(f"   {n}x {c.cardId:5d} {c.name[:38]:38s}{extra}{ace}")
    print(f"total = {total} cards, distinct = {len(cnt)}")
    aces = sum(n for cid, n in cnt.items() if cards.get(cid) and cards[cid].aceSpec)
    print(f"ACE SPEC count = {aces} (max 1)")
    over = [(cid, n) for cid, n in cnt.items() if n > 4 and cards.get(cid) and int(cards[cid].cardType) != 5]
    if over:
        print(f"!! more than 4 copies of non-basic-energy: {over}")
    basics = sum(n for cid, n in cnt.items() if cards.get(cid) and cards[cid].basic and int(cards[cid].cardType) == 0)
    print(f"basic Pokemon count = {basics}")


def validate(deck: list[int]) -> bool:
    if len(deck) != 60:
        print(f"FAIL: deck has {len(deck)} cards, need 60")
        return False
    try:
        _, start = battle_start(deck, deck)
    except Exception as exc:  # pragma: no cover
        print(f"FAIL: battle_start raised {exc}")
        return False
    ok = start.errorPlayer < 0
    print("legal deck" if ok else f"FAIL: errorPlayer={start.errorPlayer}")
    try:
        battle_finish()
    except Exception:
        pass
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--describe", action="store_true")
    args = ap.parse_args()
    deck = read_deck(args.path)
    if args.describe:
        describe(deck)
    ok = validate(deck)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
