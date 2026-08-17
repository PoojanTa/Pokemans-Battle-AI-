"""Is the Weakness fix inert in a sample-deck mirror match?"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sample_submission", "sample_submission"))
from cg.api import all_card_data  # noqa: E402

ET = {0: "C", 1: "G", 2: "R", 3: "W", 4: "L", 5: "P", 6: "F", 7: "D", 8: "M", 9: "N", 10: "C"}
cards = {c.cardId: c for c in all_card_data()}

print("sample deck Pokemon:")
for cid in (722, 723, 721):
    c = cards[cid]
    wk = ET.get(int(c.weakness)) if c.weakness is not None else None
    print(f"  {cid} {c.name[:24]:24s} attacks as {ET.get(int(c.energyType))}  weak to {wk}")

print("\nHow common is each Weakness type across all Pokemon in the pool:")
cnt = Counter()
for c in cards.values():
    if int(c.cardType) == 0 and c.weakness is not None:
        cnt[ET.get(int(c.weakness))] += 1
total = sum(cnt.values())
for t, n in cnt.most_common():
    print(f"  weak to {t}: {n:4d} ({n/total:.1%})")
print(f"\nPokemon weak to Water (our attacker type): {cnt.get('W', 0)} of {total} = {cnt.get('W',0)/total:.1%}")
