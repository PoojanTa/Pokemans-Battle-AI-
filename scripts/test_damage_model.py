"""
Unit tests for the v7 conditional-damage model and determinization fill.

These lock in the three fixes that separate v7 from v6:
  1. text-rider damage (Hammer-lanche / Riptide are not 0)
  2. determinization padding uses our own Basic Energy, not Basic {G}
  3. lethal selection prefers the attack that does not mill our own deck

Run:  python scripts/test_damage_model.py
Exit code 0 = all pass.
"""

from __future__ import annotations

import importlib.util
import os
import random
import sys
import types


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _load(agent_dir: str):
    root = _repo_root()
    sample = os.path.join(root, "sample_submission", "sample_submission")
    if sample not in sys.path:
        sys.path.insert(0, sample)
    main_py = os.path.join(root, agent_dir, "main.py")
    name = "dmgtest_" + os.path.basename(agent_dir)
    spec = importlib.util.spec_from_file_location(name, main_py)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    deck_path = os.path.join(root, agent_dir, "deck.csv")
    with open(deck_path, encoding="utf-8") as f:
        deck = [int(x.strip()) for x in f if x.strip()][:60]
    mod._OUR_DECK = list(deck)
    mod._profile_deck(list(deck))
    return mod, deck


# --------------------------------------------------------------- fake board


def _pokemon(mod, card_id, hp, max_hp, energies=(), serial=1):
    from cg.api import Card

    p = types.SimpleNamespace(
        id=card_id,
        serial=serial,
        hp=hp,
        maxHp=max_hp,
        energies=list(energies),
        energyCards=[],
        tools=[],
        preEvolution=[],
    )
    return p


def _player(mod, active=None, bench=(), hand=(), discard=(), deck_count=40, prize=6):
    return types.SimpleNamespace(
        active=[active] if active is not None else [],
        bench=list(bench),
        hand=list(hand),
        handCount=len(hand),
        discard=list(discard),
        deckCount=deck_count,
        prize=[None] * prize,
        paralyzed=False,
        asleep=False,
        confused=False,
        burned=False,
        poisoned=False,
    )


def _card_ref(cid, serial=0):
    return types.SimpleNamespace(id=cid, serial=serial)


def _state(mod, me, opp, your_index=0, turn=3):
    return types.SimpleNamespace(
        turn=turn,
        turnActionCount=0,
        yourIndex=your_index,
        firstPlayer=0,
        supporterPlayed=False,
        stadiumPlayed=False,
        energyAttached=False,
        retreated=False,
        result=-1,
        stadium=[],
        looking=None,
        players=[me, opp] if your_index == 0 else [opp, me],
    )


# ------------------------------------------------------------------- tests

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}  {detail}")
        FAILURES.append(name)


def test_hammerlanche(mod):
    """100 damage per Basic {W} Energy in the top 6; deck is ~55% energy."""
    snover = _pokemon(mod, 722, 90, 90)
    mega = _pokemon(mod, 723, 350, 350, energies=[3, 3])
    me = _player(mod, active=mega, deck_count=40)
    opp = _player(mod, active=snover, deck_count=40)
    st = _state(mod, me, opp)
    est = mod._effective_damage(1046, st)
    check(
        "Hammer-lanche is not scored as 0",
        est > 150,
        f"got {est}",
    )
    check(
        "Hammer-lanche estimate is in the plausible 250-450 band",
        250 <= est <= 450,
        f"got {est}",
    )
    fb = mod._effective_damage(1047, st)
    check("Frost Barrier keeps its printed 200", fb == 200, f"got {fb}")
    check("Hammer-lanche outranks Frost Barrier", est > fb, f"{est} vs {fb}")


def test_riptide(mod):
    """20 damage per Basic {W} Energy already in our discard pile."""
    kyogre = _pokemon(mod, 721, 150, 150, energies=[3])
    snover = _pokemon(mod, 722, 90, 90)
    for n_energy, expect in ((0, 0), (5, 100), (12, 240)):
        me = _player(mod, active=kyogre, discard=[_card_ref(3)] * n_energy)
        opp = _player(mod, active=snover)
        st = _state(mod, me, opp)
        got = mod._effective_damage(1042, st)
        check(
            f"Riptide with {n_energy} W energy in discard = {expect}",
            got == expect,
            f"got {got}",
        )


def test_non_water_discard_ignored(mod):
    """Only Basic {W} Energy counts; Grass Energy in the discard must not."""
    kyogre = _pokemon(mod, 721, 150, 150, energies=[3])
    me = _player(mod, active=kyogre, discard=[_card_ref(1)] * 8)
    opp = _player(mod, active=_pokemon(mod, 722, 90, 90))
    st = _state(mod, me, opp)
    check("Riptide ignores Basic {G} Energy", mod._effective_damage(1042, st) == 0)


def test_weakness_still_applies(mod):
    """Rider damage must still go through the Weakness multiplier."""
    kyogre = _pokemon(mod, 721, 150, 150, energies=[3])
    me = _player(mod, active=kyogre, discard=[_card_ref(3)] * 5)
    # 1153 is not guaranteed to be Water-weak; find one from the pool.
    from cg.api import all_card_data

    weak_to_water = next(
        (c for c in all_card_data() if c.weakness is not None and int(c.weakness) == 3 and c.hp),
        None,
    )
    if weak_to_water is None:
        print("  SKIP  weakness test (no Water-weak card in pool)")
        return
    defender = _pokemon(mod, weak_to_water.cardId, weak_to_water.hp, weak_to_water.hp)
    st = _state(mod, me, _player(mod, active=defender))
    check(
        "Riptide 100 doubles to 200 into Water Weakness",
        mod._effective_damage(1042, st) == 200,
        f"got {mod._effective_damage(1042, st)}",
    )


def test_self_mill_flag(mod):
    check("Hammer-lanche reports mill 6", mod._attack_self_mill(1046) == 6)
    check("Frost Barrier reports mill 0", mod._attack_self_mill(1047) == 0)
    check("Hammer-lanche flagged variable", mod._attack_is_variable(1046))
    check("Riptide flagged variable", mod._attack_is_variable(1042))


def test_our_energy_id(mod, deck):
    """Determinization padding must use the deck's own Basic Energy."""
    got = mod._our_energy_id()
    check(
        "padding energy is Basic {W} Energy (id 3), not Basic {G} (id 1)",
        got == 3,
        f"got {got}",
    )
    check("fallback energy really is the Grass one (the old bug)", mod._fallback_energy_id() == 1)


def test_deckout_gradient(mod):
    """Deck-out must be visible before the 2-card cliff, but not before ~6."""
    def side(n):
        return mod._side_score(
            _player(mod, active=_pokemon(mod, 723, 350, 350), deck_count=n), True
        )

    check("30 and 12 cards left score the same", abs(side(30) - side(12)) < 1e-9)
    check("4 cards left scores worse than 12", side(4) < side(12) - 15, f"{side(4)} vs {side(12)}")
    check("1 card left scores much worse than 4", side(1) < side(4) - 40)


def test_unmodelled_damage_floor(mod):
    """
    Attacks that print 0 and compute damage from text this parser does not
    recognise must not score 0 — that is the bug this whole session was about.
    Our own deck's attacks are recognised and must not get the crude floor.
    """
    for aid in (1042, 1046):  # Riptide, Hammer-lanche: recognised riders
        check(
            f"attack {aid} is not treated as unmodelled",
            not mod._attack_deals_unmodelled_damage(aid),
        )

    from cg.api import all_attack

    unmodelled = [
        a
        for a in all_attack()
        if mod._attack_deals_unmodelled_damage(a.attackId)
    ]
    check(
        "pool has printed-0 text-damage attacks the parser does not cover",
        len(unmodelled) > 0,
        f"got {len(unmodelled)}",
    )
    kyogre = _pokemon(mod, 721, 150, 150, energies=[3])
    st = _state(mod, _player(mod, active=kyogre), _player(mod, active=_pokemon(mod, 722, 90, 90)))
    if unmodelled:
        got = mod._text_damage_estimate(unmodelled[0].attackId, st)
        check(
            "unmodelled printed-0 damage attack gets a positive floor",
            got > 0,
            f"got {got}",
        )


def test_emergency_deck_is_legal(mod):
    d = list(mod._EMERGENCY_DECK)
    check("emergency deck has 60 cards", len(d) == 60, f"got {len(d)}")
    has_basic = any(
        (mod._card(c) is not None and mod._card(c).basic and int(mod._card(c).cardType) == 0)
        for c in d
    )
    check("emergency deck contains a Basic Pokemon", has_basic)
    from collections import Counter

    counts = Counter(c for c in d if not mod._is_basic_energy(c))
    check("emergency deck respects the 4-of rule", max(counts.values()) <= 4)


def main() -> int:
    mod, deck = _load("agents/v7")
    print("agents/v7 damage model")
    test_hammerlanche(mod)
    test_riptide(mod)
    test_non_water_discard_ignored(mod)
    test_weakness_still_applies(mod)
    test_self_mill_flag(mod)
    test_our_energy_id(mod, deck)
    test_deckout_gradient(mod)
    test_unmodelled_damage_floor(mod)
    test_emergency_deck_is_legal(mod)

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        return 1
    print("all damage-model tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
