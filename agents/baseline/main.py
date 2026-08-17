"""
Rule-based / heuristic baseline agent for Pokémon TCG AI Battle (cabt).

Entry point: agent(obs_dict) -> list[int]
Compatible with kaggle-environments cabt and the official sample contract.

Design notes for later MCTS/RL:
- Only ranks legal options from obs.select.option (never invents actions).
- Attack damage uses official all_attack() table; KO heuristic is approximate
  (ignores weakness/resistance/effects — Search API can refine later).
- Priority tables below are the main place to swap in a learned value model.
"""

from __future__ import annotations

import os
import random
from functools import lru_cache
from typing import Iterable

from cg.api import (
    AreaType,
    CardData,
    Observation,
    Option,
    OptionType,
    SelectContext,
    SelectData,
    SelectType,
    State,
    all_attack,
    all_card_data,
    to_observation_class,
)


# ---------------------------------------------------------------------------
# Deck I/O
# ---------------------------------------------------------------------------

def _deck_candidates() -> list[str]:
    """Resolve deck.csv for local cwd, agent package dir, or Kaggle eval path."""
    # Kaggle eval loads main.py via exec() — __file__ is often undefined.
    paths = ["deck.csv", "/kaggle_simulations/agent/deck.csv"]
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        paths.insert(1, os.path.join(here, "deck.csv"))
    except NameError:
        pass
    return paths


def read_deck_csv() -> list[int]:
    """Read a 60-card deck (one card ID per line)."""
    file_path = None
    for path in _deck_candidates():
        if os.path.exists(path):
            file_path = path
            break
    if file_path is None:
        raise FileNotFoundError("deck.csv not found in " + ", ".join(_deck_candidates()))

    with open(file_path, "r", encoding="utf-8") as file:
        lines = [ln.strip() for ln in file.read().splitlines() if ln.strip()]
    if len(lines) < 60:
        raise ValueError(f"deck.csv must have 60 card IDs, found {len(lines)}")
    return [int(lines[i]) for i in range(60)]


# ---------------------------------------------------------------------------
# Card / attack lookups (lazy, cached)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _card_by_id() -> dict[int, CardData]:
    return {c.cardId: c for c in all_card_data()}


@lru_cache(maxsize=1)
def _attack_damage() -> dict[int, int]:
    return {a.attackId: a.damage for a in all_attack()}


def _card(card_id: int | None) -> CardData | None:
    if card_id is None:
        return None
    return _card_by_id().get(card_id)


def _attack_dmg(attack_id: int | None) -> int:
    if attack_id is None:
        return 0
    return _attack_damage().get(attack_id, 0)


# ---------------------------------------------------------------------------
# Board helpers
# ---------------------------------------------------------------------------

def _me(state: State):
    return state.players[state.yourIndex]


def _opp(state: State):
    return state.players[1 - state.yourIndex]


def _opp_active_hp(state: State) -> int | None:
    opp = _opp(state)
    if not opp.active or opp.active[0] is None:
        return None
    return opp.active[0].hp


def _active_pokemon(state: State):
    me = _me(state)
    if not me.active or me.active[0] is None:
        return None
    return me.active[0]


def _hand_card(state: State, hand_index: int):
    me = _me(state)
    if me.hand is None or hand_index < 0 or hand_index >= len(me.hand):
        return None
    return me.hand[hand_index]


# ---------------------------------------------------------------------------
# Selection helpers
# ---------------------------------------------------------------------------

def _indices_of(options: list[Option], *types: OptionType) -> list[int]:
    wanted = set(types)
    return [i for i, o in enumerate(options) if o.type in wanted]


def _pick_one(indices: list[int], scores: Iterable[float] | None = None) -> list[int]:
    if not indices:
        return []
    if scores is None:
        return [indices[0]]
    scored = list(zip(indices, scores))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [scored[0][0]]


def _clamp_count(select: SelectData, n: int) -> int:
    return max(select.minCount, min(select.maxCount, n))


def _sample_k(indices: list[int], k: int, rng: random.Random) -> list[int]:
    """Sample k unique indices; if pool smaller than k, take all (caller must ensure legal)."""
    if k <= 0:
        return []
    if len(indices) <= k:
        return list(indices)
    return rng.sample(indices, k)


def _fill_to_min(chosen: list[int], pool: list[int], select: SelectData, rng: random.Random) -> list[int]:
    """Ensure minCount..maxCount with unique option indices."""
    out = list(dict.fromkeys(chosen))  # preserve order, unique
    remaining = [i for i in pool if i not in out]
    need = select.minCount - len(out)
    if need > 0:
        out.extend(_sample_k(remaining, need, rng))
        remaining = [i for i in remaining if i not in out]
    # Cap at maxCount
    if len(out) > select.maxCount:
        out = out[: select.maxCount]
    # If still short (shouldn't happen if pool large enough), pad randomly from all options
    if len(out) < select.minCount:
        all_idx = list(range(len(select.option)))
        leftover = [i for i in all_idx if i not in out]
        out.extend(_sample_k(leftover, select.minCount - len(out), rng))
    return out


# ---------------------------------------------------------------------------
# Context-specific policies
# ---------------------------------------------------------------------------

def _score_setup_active(opt: Option, state: State | None) -> float:
    """Prefer sturdy Basics with attack potential; slight preference for lower retreat."""
    if opt.type != OptionType.CARD or state is None:
        return 0.0
    me = _me(state)
    card = None
    if me.hand and opt.index is not None and 0 <= opt.index < len(me.hand):
        card = _card(me.hand[opt.index].id)
    if card is None:
        return 0.0

    score = float(card.hp)
    score -= 10.0 * card.retreatCost
    if card.ex or card.megaEx:
        score += 30.0
    if card.attacks:
        score += 15.0
    if card.basic:
        score += 5.0
    return score


def _score_pokemon_card_option(opt: Option, select: SelectData, state: State) -> float:
    """Score CARD options using hand / looking / deck lists when available."""
    cid = _resolve_option_card_id(opt, select, state)
    data = _card(cid) if cid is not None else None
    if data is None:
        return 0.0
    score = float(data.hp) - 8.0 * data.retreatCost
    if data.ex or data.megaEx:
        score += 25.0
    if data.attacks:
        score += 10.0
    return score


def _resolve_option_card_id(opt: Option, select: SelectData, state: State) -> int | None:
    if opt.type != OptionType.CARD:
        return None
    area = opt.area
    idx = opt.index
    if idx is None:
        return None

    # Hand
    if area == AreaType.HAND:
        me = _me(state)
        if me.hand and 0 <= idx < len(me.hand):
            return me.hand[idx].id
    # Looking zone
    if area == AreaType.LOOKING and state.looking and 0 <= idx < len(state.looking):
        c = state.looking[idx]
        return None if c is None else c.id
    # Explicit select.deck list (search effects)
    if select.deck is not None and area == AreaType.DECK and 0 <= idx < len(select.deck):
        return select.deck[idx].id
    # Active / bench by playerIndex
    pidx = opt.playerIndex if opt.playerIndex is not None else state.yourIndex
    if pidx < 0 or pidx >= len(state.players):
        return None
    pl = state.players[pidx]
    if area == AreaType.ACTIVE and pl.active and 0 <= idx < len(pl.active) and pl.active[idx]:
        return pl.active[idx].id
    if area == AreaType.BENCH and 0 <= idx < len(pl.bench):
        return pl.bench[idx].id
    if area == AreaType.DISCARD and 0 <= idx < len(pl.discard):
        return pl.discard[idx].id
    return None


def choose_setup_active(select: SelectData, state: State, rng: random.Random) -> list[int]:
    opts = select.option
    idxs = list(range(len(opts)))
    scores = [_score_setup_active(opts[i], state) for i in idxs]
    best = _pick_one(idxs, scores)
    return _fill_to_min(best, idxs, select, rng)


def choose_setup_bench(select: SelectData, state: State, rng: random.Random) -> list[int]:
    """Bench is optional when minCount==0 — still bench strong Basics if free slots."""
    opts = select.option
    if not opts:
        return []
    idxs = list(range(len(opts)))
    if select.minCount == 0 and select.maxCount == 0:
        return []

    scored = sorted(
        ((i, _score_pokemon_card_option(opts[i], select, state)) for i in idxs),
        key=lambda x: x[1],
        reverse=True,
    )
    # Take up to maxCount of positive/reasonable scores; always meet minCount
    take_n = select.maxCount
    if select.minCount == 0:
        # Optional: bench up to 2 decent Pokémon to build board, else none
        good = [i for i, s in scored if s >= 40.0]
        take_n = min(select.maxCount, max(0, min(2, len(good))))
        chosen = good[:take_n]
        return chosen  # may be empty when minCount==0

    chosen = [i for i, _ in scored[:take_n]]
    return _fill_to_min(chosen, idxs, select, rng)


def choose_yes_no(select: SelectData, state: State | None, rng: random.Random) -> list[int]:
    opts = select.option
    yes_idx = next((i for i, o in enumerate(opts) if o.type == OptionType.YES), None)
    no_idx = next((i for i, o in enumerate(opts) if o.type == OptionType.NO), None)
    ctx = select.context

    prefer_yes = True
    if ctx == SelectContext.IS_FIRST:
        prefer_yes = True  # going first usually helps tempo
    elif ctx == SelectContext.MULLIGAN:
        # Redraw if we somehow have a weak / empty hand signal; default keep (NO)
        prefer_yes = False
    elif ctx == SelectContext.ACTIVATE:
        prefer_yes = True
    elif ctx == SelectContext.FIRST_EFFECT:
        prefer_yes = True
    elif ctx == SelectContext.MORE_DEVOLVE:
        prefer_yes = False
    elif ctx == SelectContext.COIN_HEAD:
        prefer_yes = True

    pick = yes_idx if prefer_yes else no_idx
    if pick is None:
        pick = yes_idx if yes_idx is not None else no_idx
    if pick is None:
        return _sample_k(list(range(len(opts))), _clamp_count(select, select.maxCount), rng)
    return [pick]


def choose_count(select: SelectData, rng: random.Random) -> list[int]:
    """Prefer larger draws / more counters when beneficial; else max legal number."""
    opts = select.option
    number_idxs = [(i, o.number if o.number is not None else 0) for i, o in enumerate(opts) if o.type == OptionType.NUMBER]
    if not number_idxs:
        return _sample_k(list(range(len(opts))), _clamp_count(select, select.maxCount), rng)

    ctx = select.context
    # Prefer max for draws and damage placement; max remove as well
    number_idxs.sort(key=lambda x: x[1], reverse=True)
    if ctx in (
        SelectContext.DRAW_COUNT,
        SelectContext.DAMAGE_COUNTER_COUNT,
        SelectContext.REMOVE_DAMAGE_COUNTER_COUNT,
    ):
        return [number_idxs[0][0]]
    return [number_idxs[0][0]]


def choose_main(select: SelectData, state: State, rng: random.Random) -> list[int]:
    """
    Main-phase priority (Stage 4) — develop board, then attack:
      1. ATTACH energy (prefer Active)
      2. EVOLVE
      3. Useful PLAY (Pokémon / Item / Supporter / Tool / Stadium)
      4. ABILITY
      5. ATTACK (lethal first, else highest printed damage)
      6. RETREAT if Active is critically low HP and bench exists
      7. END
    Returns one option index (MAIN maxCount is typically 1).
    """
    opts = select.option
    if not opts:
        return []

    opp_hp = _opp_active_hp(state)

    # --- ATTACH ---
    attach_idxs = _indices_of(opts, OptionType.ATTACH)
    if attach_idxs:
        def attach_score(i: int) -> float:
            o = opts[i]
            if o.inPlayArea == AreaType.ACTIVE:
                return 100.0
            return 50.0 - (o.inPlayIndex or 0)

        attach_idxs.sort(key=attach_score, reverse=True)
        return [attach_idxs[0]]

    # --- EVOLVE ---
    evolve_idxs = _indices_of(opts, OptionType.EVOLVE)
    if evolve_idxs:
        def evolve_score(i: int) -> float:
            o = opts[i]
            bonus = 40.0 if o.inPlayArea == AreaType.ACTIVE else 20.0
            hand_card = (
                _hand_card(state, o.index)
                if o.area == AreaType.HAND and o.index is not None
                else None
            )
            data = _card(hand_card.id) if hand_card else None
            if data:
                if data.stage2:
                    bonus += 30.0
                if data.ex or data.megaEx:
                    bonus += 25.0
                bonus += data.hp / 10.0
            return bonus

        evolve_idxs.sort(key=evolve_score, reverse=True)
        return [evolve_idxs[0]]

    # --- PLAY ---
    play_idxs = _indices_of(opts, OptionType.PLAY)
    if play_idxs:
        def play_score(i: int) -> float:
            o = opts[i]
            hc = _hand_card(state, o.index) if o.index is not None else None
            data = _card(hc.id) if hc else None
            if data is None:
                return 1.0
            # CardType: POKEMON=0 ITEM=1 TOOL=2 SUPPORTER=3 STADIUM=4 BASIC_ENERGY=5 SPECIAL_ENERGY=6
            ct = int(data.cardType)
            if ct == 0:
                return 80.0 + data.hp / 10.0
            if ct == 3:
                return 70.0 if not state.supporterPlayed else 5.0
            if ct == 1:
                return 60.0
            if ct == 2:
                return 55.0
            if ct == 4:
                return 50.0 if not state.stadiumPlayed else 5.0
            if ct == 6:
                return 45.0
            return 20.0

        play_idxs.sort(key=play_score, reverse=True)
        return [play_idxs[0]]

    # --- ABILITY ---
    ability_idxs = _indices_of(opts, OptionType.ABILITY)
    if ability_idxs:
        return [ability_idxs[0]]

    # --- ATTACK (lethal > high damage; 0-damage still beats END) ---
    attack_idxs = _indices_of(opts, OptionType.ATTACK)
    if attack_idxs:
        scored = []
        for i in attack_idxs:
            dmg = _attack_dmg(opts[i].attackId)
            lethal = 1.0 if (opp_hp is not None and dmg >= opp_hp) else 0.0
            scored.append((i, lethal * 1e6 + dmg))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [scored[0][0]]

    # --- RETREAT ---
    retreat_idxs = _indices_of(opts, OptionType.RETREAT)
    if retreat_idxs and not state.retreated:
        active = _active_pokemon(state)
        if active and active.maxHp > 0 and (active.hp / active.maxHp) < 0.35 and _me(state).bench:
            return [retreat_idxs[0]]

    # --- END ---
    end_idxs = _indices_of(opts, OptionType.END)
    if end_idxs:
        return [end_idxs[0]]

    return [0]


def choose_cardish(select: SelectData, state: State, rng: random.Random) -> list[int]:
    """Generic CARD / ATTACHED / ENERGY / EVOLVE / ATTACK / SKILL selections."""
    opts = select.option
    idxs = list(range(len(opts)))
    if not idxs:
        return []

    ctx = select.context
    st = select.type

    # Attack picker (nested attack choice)
    if st == SelectType.ATTACK or ctx in (SelectContext.ATTACK, SelectContext.DISABLE_ATTACK):
        scored = [(i, _attack_dmg(opts[i].attackId)) for i in idxs]
        scored.sort(key=lambda x: x[1], reverse=True)
        chosen = [scored[0][0]]
        return _fill_to_min(chosen, idxs, select, rng)

    # Damage / KO targeting: hit opponent Active if present, else highest HP threat
    if ctx in (
        SelectContext.DAMAGE,
        SelectContext.DAMAGE_COUNTER,
        SelectContext.DAMAGE_COUNTER_ANY,
    ):
        scored = []
        for i in idxs:
            o = opts[i]
            pidx = o.playerIndex if o.playerIndex is not None else -1
            # Prefer opponent's Pokémon
            prefer = 100.0 if pidx == (1 - state.yourIndex) else 0.0
            if o.area == AreaType.ACTIVE:
                prefer += 50.0
            scored.append((i, prefer))
        scored.sort(key=lambda x: x[1], reverse=True)
        k = _clamp_count(select, select.maxCount)
        chosen = [i for i, _ in scored[:k]]
        return _fill_to_min(chosen, idxs, select, rng)

    # Heal / remove damage: prefer our Active
    if ctx in (SelectContext.HEAL, SelectContext.REMOVE_DAMAGE_COUNTER):
        scored = []
        for i in idxs:
            o = opts[i]
            pidx = o.playerIndex if o.playerIndex is not None else state.yourIndex
            prefer = 100.0 if pidx == state.yourIndex else 0.0
            if o.area == AreaType.ACTIVE:
                prefer += 50.0
            scored.append((i, prefer))
        scored.sort(key=lambda x: x[1], reverse=True)
        k = _clamp_count(select, select.maxCount)
        chosen = [i for i, _ in scored[:k]]
        return _fill_to_min(chosen, idxs, select, rng)

    # Switch / to-active: prefer high HP / low damage bench
    if ctx in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
        scored = [(i, _score_pokemon_card_option(opts[i], select, state)) for i in idxs]
        scored.sort(key=lambda x: x[1], reverse=True)
        chosen = [scored[0][0]]
        return _fill_to_min(chosen, idxs, select, rng)

    # Discard: prefer energy from Active if forced, else lowest-value hand cards
    if ctx in (
        SelectContext.DISCARD,
        SelectContext.DISCARD_ENERGY_CARD,
        SelectContext.DISCARD_TOOL_CARD,
        SelectContext.DISCARD_CARD_OR_ATTACHED_CARD,
        SelectContext.DISCARD_ENERGY,
    ):
        # Take minCount cheapest options (index order as weak proxy) — meet minimum only
        k = select.minCount
        chosen = idxs[:k] if k > 0 else ([] if select.minCount == 0 else idxs[:1])
        if select.minCount == 0 and select.maxCount > 0:
            return []  # optional discard → skip
        return _fill_to_min(chosen, idxs, select, rng)

    # Default card pick: best scored, meeting min..max
    scored = [(i, _score_pokemon_card_option(opts[i], select, state)) for i in idxs]
    scored.sort(key=lambda x: x[1], reverse=True)
    k = _clamp_count(select, select.maxCount if select.minCount > 0 else min(select.maxCount, 1))
    if select.minCount == 0 and select.maxCount > 0:
        # Optional multi-select: take up to 1 good card if score > 0
        good = [i for i, s in scored if s > 0]
        chosen = good[:1]
        return chosen
    chosen = [i for i, _ in scored[:k]]
    return _fill_to_min(chosen, idxs, select, rng)


def choose_special_condition(select: SelectData, rng: random.Random) -> list[int]:
    opts = select.option
    idxs = list(range(len(opts)))
    if not idxs:
        return []
    # Prefer Paralyze > Sleep > Confuse > Burn > Poison when applying;
    # when recovering, any is fine — take first.
    priority = {3: 50, 2: 40, 4: 30, 1: 20, 0: 10}  # SpecialConditionType values
    if select.context == SelectContext.AFFECT_SPECIAL_CONDITION:
        scored = []
        for i in idxs:
            sc = opts[i].specialConditionType
            scored.append((i, priority.get(int(sc) if sc is not None else -1, 0)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return _fill_to_min([scored[0][0]], idxs, select, rng)
    return _fill_to_min([idxs[0]], idxs, select, rng)


# ---------------------------------------------------------------------------
# Agent entry
# ---------------------------------------------------------------------------

_rng = random.Random()


def agent(obs_dict: dict) -> list[int]:
    """cabt agent entry: return deck (first call) or option indices."""
    obs: Observation = to_observation_class(obs_dict)

    # Deck submission phase
    if obs.select is None:
        return read_deck_csv()

    select = obs.select
    state = obs.current
    opts = select.option

    # Empty option list / zero max
    if not opts or select.maxCount == 0:
        return []

    st = select.type
    ctx = select.context

    # YES / NO
    if st == SelectType.YES_NO:
        return choose_yes_no(select, state, _rng)

    # COUNT
    if st == SelectType.COUNT:
        return choose_count(select, _rng)

    # MAIN phase
    if st == SelectType.MAIN or ctx == SelectContext.MAIN:
        if state is None:
            return _sample_k(list(range(len(opts))), _clamp_count(select, 1), _rng)
        return choose_main(select, state, _rng)

    # Setup
    if ctx == SelectContext.SETUP_ACTIVE_POKEMON and state is not None:
        return choose_setup_active(select, state, _rng)
    if ctx == SelectContext.SETUP_BENCH_POKEMON and state is not None:
        return choose_setup_bench(select, state, _rng)

    # Special condition
    if st == SelectType.SPECIAL_CONDITION:
        return choose_special_condition(select, _rng)

    # Card-like / energy / evolve / skill / attached
    if state is not None:
        return choose_cardish(select, state, _rng)

    # Absolute fallback: random legal selection of maxCount (sample style)
    k = _clamp_count(select, select.maxCount)
    return _sample_k(list(range(len(opts))), k, _rng)

