"""Rank non-ex (single prize) attackers by damage, with stage filter."""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(
    0,
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "sample_submission", "sample_submission")
    ),
)

from cg.api import all_card_data, all_attack  # noqa: E402

ETYPE = {0: "-", 1: "G", 2: "R", 3: "W", 4: "L", 5: "P", 6: "F", 7: "D", 8: "M", 9: "N", 10: "C"}


def etxt(es):
    return "".join(ETYPE.get(int(e), "?") for e in es)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="basic")
    ap.add_argument("--max-cost", type=int, default=3)
    ap.add_argument("--top", type=int, default=40)
    args = ap.parse_args()

    cards = all_card_data()
    atk = {a.attackId: a for a in all_attack()}
    rows = []
    for c in cards:
        if int(c.cardType) != 0 or c.ex or c.megaEx:
            continue
        if args.stage == "basic" and not c.basic:
            continue
        if args.stage == "s1" and not c.stage1:
            continue
        if args.stage == "s2" and not c.stage2:
            continue
        for aid in c.attacks:
            a = atk.get(aid)
            if a is None or len(a.energies) > args.max_cost:
                continue
            rows.append((a.damage, c, a))
    rows.sort(key=lambda r: r[0], reverse=True)
    seen = set()
    n = 0
    for dmg, c, a in rows:
        if c.cardId in seen:
            continue
        seen.add(c.cardId)
        print(
            f"{c.cardId:5d} {c.name[:32]:32s} hp={c.hp:3d} rt={c.retreatCost} "
            f"typ={ETYPE.get(int(c.energyType)):2s} evo<-{str(c.evolvesFrom)[:16]:16s} | "
            f"{a.name[:20]:20s} {dmg:4d}/{len(a.energies)} ({etxt(a.energies)})"
        )
        if a.text:
            print(f"        ATK: {a.text[:160]}")
        for s in c.skills:
            print(f"        AB : {s.name}: {s.text[:140]}")
        n += 1
        if n >= args.top:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
