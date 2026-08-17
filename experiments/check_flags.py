import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sample_submission", "sample_submission"))
from cg.api import all_card_data  # noqa: E402

cards = {c.cardId: c for c in all_card_data()}
for cid in (756, 723, 979, 1002, 631, 678, 772, 1056, 337, 682, 62, 46, 336):
    c = cards[cid]
    print(
        f"{cid:5d} {c.name[:28]:28s} ex={c.ex!s:5s} megaEx={c.megaEx!s:5s} basic={c.basic!s:5s} "
        f"s1={c.stage1!s:5s} tera={c.tera!s:5s} wk={c.weakness} et={int(c.energyType)} rt={c.retreatCost}"
    )
