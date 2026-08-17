"""Sanity-check the v2 trainer classifier and deck ranking."""
from __future__ import annotations

import importlib.util
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sample_submission", "sample_submission"))

spec = importlib.util.spec_from_file_location("v2main", os.path.join(ROOT, "agents", "v2", "main.py"))
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)

CHECK = {
    1121: "Ultra Ball",
    1145: "Mega Signal",
    1205: "Cyrano",
    1227: "Lillie's Determination",
    1235: "Waitress",
    1182: "Boss's Orders",
    1208: "Iris's Fighting Spirit",
    1122: "Pokegear 3.0",
    1097: "Night Stretcher",
    1123: "Switch",
    1118: "Energy Retrieval",
    1158: "Maximum Belt",
}
print("=== trainer tags ===")
for cid, name in CHECK.items():
    print(f"{cid:5d} {name:26s} tags={sorted(v2._tags(cid))} draw={v2._draw_amount(cid)}")

print()
for deck_dir in ("v2", "v2_zacian", "v2_lucario", "v2_waterfix"):
    path = os.path.join(ROOT, "agents", deck_dir, "deck.csv")
    if not os.path.exists(path):
        continue
    with open(path, encoding="utf-8") as f:
        deck = [int(x) for x in f.read().split() if x.strip()]
    v2._profile_deck(deck)
    ranked = sorted(v2._DECK_ATTACKERS.items(), key=lambda kv: -kv[1])
    print(f"=== {deck_dir} (best rank {v2._DECK_BEST_RANK:.0f}) ===")
    for cid, q in ranked:
        c = v2._card(cid)
        print(f"   {cid:5d} {c.name[:30]:30s} rank={q:7.1f} prize={v2._prize_value(cid)}")
