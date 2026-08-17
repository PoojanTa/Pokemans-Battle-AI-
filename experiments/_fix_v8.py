"""Fix v8 split: inject determinization helpers into heuristics; strip duplicate prior."""
from __future__ import annotations

from pathlib import Path

root = Path(__file__).resolve().parents[1] / "agents" / "v8"
src = (root / "_v7_source.py").read_text(encoding="utf-8").splitlines(keepends=True)

start = end_opp = None
for i, line in enumerate(src):
    if line.startswith("# ------------------------------------------------------- determinization"):
        start = i
    if line.startswith("def _opponent_prior"):
        end_opp = i
        break
assert start is not None and end_opp is not None
helpers = "".join(src[start:end_opp])

lazy = '''
def _fill_hidden(obs, decklist, rng):
    """Lazy re-export so expectimax uses belief templates."""
    from belief import fill_hidden
    return fill_hidden(obs, decklist, rng)

'''

heur = (root / "heuristics.py").read_text(encoding="utf-8")
marker = "# ------------------------------------------------------------------- search helpers"
if marker not in heur:
    raise SystemExit("marker missing in heuristics.py")
if "def _visible_card_ids" not in heur:
    heur = heur.replace(marker, helpers + lazy + "\n" + marker)
    (root / "heuristics.py").write_text(heur, encoding="utf-8", newline="\n")
    print("heuristics: injected helpers")
else:
    print("heuristics: helpers already present")

sis = (root / "search_ismcts.py").read_text(encoding="utf-8")
lines = sis.splitlines(keepends=True)
out: list[str] = []
i = 0
while i < len(lines):
    if lines[i].startswith("def _action_prior("):
        i += 1
        while i < len(lines) and not (
            lines[i].startswith("def ") or lines[i].startswith("class ")
        ):
            i += 1
        continue
    out.append(lines[i])
    i += 1
text = "".join(out)
if "def _action_prior" in text:
    raise SystemExit("failed to strip _action_prior")
if "from rl_prior import action_prior as _action_prior" not in text:
    raise SystemExit("rl_prior import missing")
(root / "search_ismcts.py").write_text(text, encoding="utf-8", newline="\n")
print("search_ismcts: stripped duplicate _action_prior")

# Fix main.py to sync heuristics._OUR_DECK
main = '''\
"""today-v1 / v8 cabt agent entry (belief templates + adaptive ISMCTS + RL stub).

Kaggle loads this file via exec() with no `__file__`. Sibling modules
(`heuristics`, `belief`, `search_ismcts`, `rl_prior`) must sit next to main.py
in the submission archive (see scripts/package_submission.py).
"""
from __future__ import annotations

from cg.api import search_end, to_observation_class

import heuristics as H
from search_ismcts import search_choose


def agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        H._OUR_DECK = H.read_deck_csv()
        H._profile_deck(H._OUR_DECK)
        return H._OUR_DECK

    if H._OUR_DECK is None:
        try:
            H._OUR_DECK = H.read_deck_csv()
        except Exception:
            H._OUR_DECK = list(H._EMERGENCY_DECK)
        H._profile_deck(H._OUR_DECK)

    try:
        choice = search_choose(obs, H._OUR_DECK, H._rng, H._time_budget(obs_dict))
        if choice is not None:
            return choice
    except Exception:
        try:
            search_end()
        except Exception:
            pass

    try:
        return H.choose_action(obs.select, obs.current, H._rng)
    except Exception:
        sel = obs.select
        n = len(sel.option)
        k = max(sel.minCount, min(sel.maxCount, 1))
        return list(range(min(k, n)))
'''
(root / "main.py").write_text(main, encoding="utf-8", newline="\n")
print("main.py rewritten")
print("sizes:", {p.name: p.stat().st_size for p in root.glob("*.py")})
