"""Rank Pokemon attackers in the cabt pool by damage-per-energy and raw damage."""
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

ETYPE = {0: "-", 1: "G", 2: "R", 3: "W", 4: "L", 5: "P", 6: "F", 7: "D", 8: "M", 9: "N", 10: "C", 11: "?"}


def etxt(es):
    return "".join(ETYPE.get(int(e), "?") for e in es)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="any", help="basic|s1|s2|any")
    ap.add_argument("--ex", action="store_true")
    ap.add_argument("--mega", action="store_true")
    ap.add_argument("--max-cost", type=int, default=99)
    ap.add_argument("--min-dmg", type=int, default=0)
    ap.add_argument("--energy", default=None, help="filter attacker energyType letter e.g. W")
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--sort", default="dpe", choices=["dpe", "dmg", "hp"])
    args = ap.parse_args()

    cards = all_card_data()
    atk = {a.attackId: a for a in all_attack()}
    rows = []
    for c in cards:
        if int(c.cardType) != 0:
            continue
        if args.stage == "basic" and not c.basic:
            continue
        if args.stage == "s1" and not c.stage1:
            continue
        if args.stage == "s2" and not c.stage2:
            continue
        if args.ex and not c.ex:
            continue
        if args.mega and not c.megaEx:
            continue
        if args.energy and ETYPE.get(int(c.energyType)) != args.energy:
            continue
        for aid in c.attacks:
            a = atk.get(aid)
            if a is None:
                continue
            cost = len(a.energies)
            if cost > args.max_cost or a.damage < args.min_dmg:
                continue
            dpe = a.damage / max(cost, 1)
            rows.append((dpe, a.damage, c, a, cost))

    key = {"dpe": lambda r: (r[0], r[1]), "dmg": lambda r: (r[1], r[0]), "hp": lambda r: (r[2].hp, r[1])}[args.sort]
    rows.sort(key=key, reverse=True)
    seen = set()
    n = 0
    for dpe, dmg, c, a, cost in rows:
        if c.cardId in seen:
            continue
        seen.add(c.cardId)
        tags = "".join(
            [
                "B" if c.basic else "",
                "1" if c.stage1 else "",
                "2" if c.stage2 else "",
                "E" if c.ex else "",
                "M" if c.megaEx else "",
                "T" if c.tera else "",
            ]
        )
        print(
            f"{c.cardId:5d} {c.name[:34]:34s} hp={c.hp:3d} rt={c.retreatCost} "
            f"typ={ETYPE.get(int(c.energyType)):2s} [{tags:5s}] evo<-{str(c.evolvesFrom)[:18]:18s} "
            f"| {a.name[:22]:22s} {dmg:4d} dmg / {cost} ({etxt(a.energies)}) dpe={dpe:5.1f}"
        )
        if a.text:
            print(f"        {a.text[:170]}")
        n += 1
        if n >= args.top:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
