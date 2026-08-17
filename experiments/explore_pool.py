"""Dump the legal cabt card pool grouped by type, with attack details."""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

sys.path.insert(
    0,
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "sample_submission", "sample_submission")
    ),
)

from cg.api import all_card_data, all_attack  # noqa: E402

CT_NAME = {0: "POKEMON", 1: "ITEM", 2: "TOOL", 3: "SUPPORTER", 4: "STADIUM", 5: "ENERGY?", 6: "ENERGY?"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", type=int, default=None)
    ap.add_argument("--grep", default=None)
    ap.add_argument("--attacks", action="store_true")
    ap.add_argument("--ids", default=None, help="comma list of card ids")
    args = ap.parse_args()

    cards = all_card_data()
    atk = {a.attackId: a for a in all_attack()}

    if args.ids:
        want = {int(x) for x in args.ids.split(",")}
        sel = [c for c in cards if c.cardId in want]
    else:
        sel = cards
        if args.type is not None:
            sel = [c for c in sel if int(c.cardType) == args.type]
        if args.grep:
            g = args.grep.lower()
            sel = [
                c
                for c in sel
                if g in c.name.lower() or any(g in s.text.lower() for s in c.skills)
            ]

    if not args.ids and args.type is None and not args.grep:
        print(f"total cards: {len(cards)}")
        by_type = defaultdict(list)
        for c in cards:
            by_type[int(c.cardType)].append(c)
        for t, lst in sorted(by_type.items()):
            print(f"  cardType {t} ({CT_NAME.get(t,'?')}): {len(lst)}")
        return 0

    for c in sel:
        tags = []
        if c.basic:
            tags.append("basic")
        if c.stage1:
            tags.append("s1")
        if c.stage2:
            tags.append("s2")
        if c.ex:
            tags.append("ex")
        if c.megaEx:
            tags.append("MEGA")
        if c.tera:
            tags.append("tera")
        if c.aceSpec:
            tags.append("ACESPEC")
        head = (
            f"{c.cardId:5d} {c.name[:42]:42s} t={int(c.cardType)} hp={c.hp:3d} "
            f"rt={c.retreatCost} et={int(c.energyType)} wk={c.weakness} "
            f"evo<-{c.evolvesFrom} [{','.join(tags)}]"
        )
        print(head)
        for s in c.skills:
            print(f"        SKILL {s.name}: {s.text[:220]}")
        if args.attacks or args.ids:
            for aid in c.attacks:
                a = atk.get(aid)
                if a is None:
                    continue
                print(
                    f"        ATK  {a.name[:28]:28s} dmg={a.damage:4d} "
                    f"cost={[int(e) for e in a.energies]} :: {a.text[:200]}"
                )
    print(f"\n({len(sel)} cards)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
