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
try:
    import az_diag as _az_diag

    _az_diag.install()
    _az_diag.mark_net(_WEIGHTS_OK)
except Exception:
    _az_diag = None  # type: ignore


def _legalize(select, choice: list[int] | None) -> list[int] | None:
    if select is None or choice is None:
        return choice
    n = len(select.option)
    if n <= 0:
        return choice
    ok = True
    out: list[int] = []
    for i in choice:
        if isinstance(i, int) and 0 <= i < n:
            out.append(i)
        else:
            ok = False
    if ok:
        if _az_diag is not None:
            try:
                _az_diag.record_choice_ok()
            except Exception:
                pass
        return choice
    if _az_diag is not None:
        try:
            _az_diag.record_invalid_adj()
        except Exception:
            pass
    k = max(select.minCount, min(select.maxCount, max(len(out), 1)))
    if out:
        return out[:k]
    return list(range(min(k, n)))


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
        legal = _legalize(obs.select, choice)
        if legal is not None:
            return legal
    except Exception:
        try:
            search_end()
        except Exception:
            pass
        if _az_diag is not None:
            try:
                _az_diag.record_search(path="exception")
            except Exception:
                pass

    try:
        fb = H.choose_action(obs.select, obs.current, H._rng)
        legal = _legalize(obs.select, fb)
        if legal is not None:
            return legal
        return fb
    except Exception:
        sel = obs.select
        n = len(sel.option)
        k = max(sel.minCount, min(sel.maxCount, 1))
        return list(range(min(k, n)))
