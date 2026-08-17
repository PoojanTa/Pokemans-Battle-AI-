"""AlphaZero-guided ISMCTS agent (v8 world model + learned prior/value).

Belief templates OFF by default. Network weights (`policy_weights.json`) are
loaded at import; if missing, behaviour matches v8 heuristic ISMCTS.
"""
from __future__ import annotations

from cg.api import search_end, to_observation_class

import heuristics as H
from net import load_net
from search_ismcts import search_choose

# Eager-load so a missing/corrupt weight file fails loudly in verify/smoke,
# not silently mid-episode. Fallback path still works if load returns None.
_WEIGHTS_OK = load_net() is not None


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
