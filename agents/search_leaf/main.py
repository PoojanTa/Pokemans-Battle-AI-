"""
Stage-6/7-lite search-assisted agent for Pokémon TCG AI Battle (cabt).

Entry point: agent(obs_dict) -> list[int]

- Uses Stage-5 heuristic as base policy / leaf evaluator.
- On MAIN (and a few high-branch contexts), Search API lookahead via
  search_begin / search_step / search_release / search_end.
- Multi-sample hidden-info determinization: mean score + soft vote across fills.
- Optional Stage-7 expectimax expand (disabled; regressed in local A/B).
- Leaf eval always fixed to root_player (not shifting yourIndex).
- Falls back to heuristic on any search error or missing search_begin_input.
"""

from __future__ import annotations

import os
import random
import time
from collections import Counter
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
    search_begin,
    search_end,
    search_release,
    search_step,
    to_observation_class,
)

# Search budget (keep under act timeouts; native lib is single-threaded).
# Best local config (N=50): multi-det=4 + vote/mean, depth=2, no deep expand
# → ~60–64% vs first, ~90–96% vs random. Deeper expectimax expand regressed (~46%).
_SEARCH_DEPTH = 2
_SEARCH_BRANCH = 4
_SEARCH_TIME_BUDGET_S = 0.65
_SEARCH_MAX_OPTIONS = 14
_SEARCH_DETERMINIZATIONS = 4
_SEARCH_OVERRIDE_MARGIN = 18.0
_SEARCH_EXPAND_OUR_TURNS = False


# Known sample-deck card IDs (deck-specific boosts; unknown IDs still work).
_CID_MEGA_ABOMASNOW = 723
_CID_SNOVER = 722
_CID_KYOGRE = 721
_CID_MEGA_SIGNAL = 1145
_CID_CYRANO = 1205
_CID_LILLIE = 1227
_CID_WAITRESS = 1235
_CID_MAX_BELT = 1158
_CID_WATER_ENERGY = 3
_CID_BOSS_ORDERS = 1182
_CID_ULTRA_BALL = 1121
_CID_NIGHT_STRETCHER = 1097
_CID_SWITCH = 1123


def _deck_candidates() -> list[str]:
    # Kaggle eval loads main.py via exec() — __file__ is often undefined.
    paths = ["deck.csv", "/kaggle_simulations/agent/deck.csv"]
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        paths.insert(1, os.path.join(here, "deck.csv"))
    except NameError:
        pass
    return paths


def read_deck_csv() -> list[int]:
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


@lru_cache(maxsize=1)
def _card_by_id() -> dict[int, CardData]:
    return {c.cardId: c for c in all_card_data()}


@lru_cache(maxsize=1)
def _attack_damage() -> dict[int, int]:
    return {a.attackId: a.damage for a in all_attack()}


@lru_cache(maxsize=1)
def _attack_energy_count() -> dict[int, int]:
    return {a.attackId: len(a.energies) for a in all_attack()}


def _card(card_id: int | None) -> CardData | None:
    if card_id is None:
        return None
    return _card_by_id().get(card_id)


def _attack_dmg(attack_id: int | None) -> int:
    if attack_id is None:
        return 0
    return _attack_damage().get(attack_id, 0)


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


def _hand_card(state: State, hand_index: int | None):
    if hand_index is None:
        return None
    me = _me(state)
    if me.hand is None or hand_index < 0 or hand_index >= len(me.hand):
        return None
    return me.hand[hand_index]


def _prizes_left(player) -> int:
    return len(player.prize) if player.prize is not None else 6


def _board_features(state: State) -> dict[str, float]:
    me, opp = _me(state), _opp(state)
    active = _active_pokemon(state)
    opp_hp = _opp_active_hp(state)
    my_prizes = _prizes_left(me)
    opp_prizes = _prizes_left(opp)
    energy_on_active = len(active.energies) if active else 0
    my_hp_frac = (active.hp / active.maxHp) if active and active.maxHp > 0 else 0.0
    return {
        "my_prizes": float(my_prizes),
        "opp_prizes": float(opp_prizes),
        "prize_lead": float(opp_prizes - my_prizes),  # positive => we are ahead
        "opp_hp": float(opp_hp if opp_hp is not None else 999),
        "energy_on_active": float(energy_on_active),
        "my_hp_frac": my_hp_frac,
        "bench_count": float(len(me.bench)),
        "turn": float(state.turn),
    }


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
    if k <= 0:
        return []
    if len(indices) <= k:
        return list(indices)
    return rng.sample(indices, k)


def _fill_to_min(chosen: list[int], pool: list[int], select: SelectData, rng: random.Random) -> list[int]:
    out = list(dict.fromkeys(chosen))
    remaining = [i for i in pool if i not in out]
    need = select.minCount - len(out)
    if need > 0:
        out.extend(_sample_k(remaining, need, rng))
        remaining = [i for i in remaining if i not in out]
    if len(out) > select.maxCount:
        out = out[: select.maxCount]
    if len(out) < select.minCount:
        all_idx = list(range(len(select.option)))
        leftover = [i for i in all_idx if i not in out]
        out.extend(_sample_k(leftover, select.minCount - len(out), rng))
    return out


def _resolve_option_card_id(opt: Option, select: SelectData, state: State) -> int | None:
    if opt.type != OptionType.CARD:
        return None
    area = opt.area
    idx = opt.index
    if idx is None:
        return None
    if area == AreaType.HAND:
        me = _me(state)
        if me.hand and 0 <= idx < len(me.hand):
            return me.hand[idx].id
    if area == AreaType.LOOKING and state.looking and 0 <= idx < len(state.looking):
        c = state.looking[idx]
        return None if c is None else c.id
    if select.deck is not None and area == AreaType.DECK and 0 <= idx < len(select.deck):
        return select.deck[idx].id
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


def _score_pokemon_card_option(opt: Option, select: SelectData, state: State) -> float:
    cid = _resolve_option_card_id(opt, select, state)
    data = _card(cid) if cid is not None else None
    if data is None:
        return 0.0
    score = float(data.hp) - 8.0 * data.retreatCost
    if data.ex or data.megaEx:
        score += 25.0
    if data.attacks:
        score += 10.0
    if cid == _CID_MEGA_ABOMASNOW:
        score += 80.0
    if cid == _CID_KYOGRE:
        score += 40.0
    if cid == _CID_SNOVER:
        score += 35.0
    return score


def _score_setup_active(opt: Option, state: State | None) -> float:
    if opt.type != OptionType.CARD or state is None:
        return 0.0
    me = _me(state)
    card = None
    if me.hand and opt.index is not None and 0 <= opt.index < len(me.hand):
        card = _card(me.hand[opt.index].id)
    if card is None:
        return 0.0
    # Prefer Kyogre (high damage basic) slightly over Snover for Active; Snover is fine too.
    score = float(card.hp) - 10.0 * card.retreatCost
    if card.ex or card.megaEx:
        score += 30.0
    if card.attacks:
        score += 15.0
    if card.basic:
        score += 5.0
    if me.hand:
        hand_ids = {c.id for c in me.hand}
        if card.cardId == _CID_SNOVER and _CID_MEGA_ABOMASNOW in hand_ids:
            score += 60.0  # can evolve soon
        if card.cardId == _CID_KYOGRE:
            score += 45.0
        if card.cardId == _CID_SNOVER:
            score += 35.0
    return score


def choose_setup_active(select: SelectData, state: State, rng: random.Random) -> list[int]:
    opts = select.option
    idxs = list(range(len(opts)))
    scores = [_score_setup_active(opts[i], state) for i in idxs]
    best = _pick_one(idxs, scores)
    return _fill_to_min(best, idxs, select, rng)


def choose_setup_bench(select: SelectData, state: State, rng: random.Random) -> list[int]:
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
    take_n = select.maxCount
    if select.minCount == 0:
        good = [i for i, s in scored if s >= 40.0]
        take_n = min(select.maxCount, max(0, min(2, len(good))))
        return good[:take_n]

    chosen = [i for i, _ in scored[:take_n]]
    return _fill_to_min(chosen, idxs, select, rng)


def choose_yes_no(select: SelectData, state: State | None, rng: random.Random) -> list[int]:
    opts = select.option
    yes_idx = next((i for i, o in enumerate(opts) if o.type == OptionType.YES), None)
    no_idx = next((i for i, o in enumerate(opts) if o.type == OptionType.NO), None)
    ctx = select.context

    prefer_yes = True
    if ctx == SelectContext.IS_FIRST:
        prefer_yes = True
    elif ctx == SelectContext.MULLIGAN:
        prefer_yes = False
        if state is not None:
            me = _me(state)
            if me.hand:
                basics = sum(1 for c in me.hand if (_card(c.id) and _card(c.id).basic))
                prefer_yes = basics == 0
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
    opts = select.option
    number_idxs = [
        (i, o.number if o.number is not None else 0)
        for i, o in enumerate(opts)
        if o.type == OptionType.NUMBER
    ]
    if not number_idxs:
        return _sample_k(list(range(len(opts))), _clamp_count(select, select.maxCount), rng)
    number_idxs.sort(key=lambda x: x[1], reverse=True)
    return [number_idxs[0][0]]


def _hand_has(state: State, card_id: int) -> bool:
    me = _me(state)
    return bool(me.hand) and any(c.id == card_id for c in me.hand)


def _in_play_ids(state: State) -> set[int]:
    me = _me(state)
    ids: set[int] = set()
    if me.active and me.active[0] is not None:
        ids.add(me.active[0].id)
    for p in me.bench:
        ids.add(p.id)
    return ids


def _best_active_attack_damage(state: State) -> float:
    """Printed attack damage on Active (Max Belt approximated)."""
    active = _active_pokemon(state)
    if active is None:
        return 0.0
    data = _card(active.id)
    if data is None or not data.attacks:
        return 0.0
    tool_bonus = 0.0
    if active.tools and any(tc.id == _CID_MAX_BELT for tc in active.tools):
        tool_bonus = 50.0
    best = 0.0
    for aid in data.attacks:
        best = max(best, float(_attack_dmg(aid)) + tool_bonus)
    return best


def _play_card_score(cid: int | None, state: State, feat: dict[str, float]) -> float:
    data = _card(cid) if cid is not None else None
    if data is None:
        return 5.0
    ct = int(data.cardType)
    score = 20.0

    if ct == 0:  # Pokémon
        score = 90.0 + data.hp / 10.0
        if cid == _CID_SNOVER:
            # Bench evolution target if Mega not in play
            score = 110.0 if _CID_MEGA_ABOMASNOW not in _in_play_ids(state) else 70.0
        if cid == _CID_KYOGRE:
            score = 95.0 if not _in_play_ids(state) else 75.0
        if data.basic and feat["bench_count"] >= 4:
            score -= 40.0
        return score

    if ct == 3:  # Supporter
        if state.supporterPlayed:
            return 2.0
        if cid == _CID_MEGA_SIGNAL or cid == _CID_CYRANO:
            # Search for Mega / ex — critical when not holding Mega
            if _hand_has(state, _CID_MEGA_ABOMASNOW):
                return 40.0
            # Slightly prefer once Snover is already on board (evo path ready)
            return 168.0 if _CID_SNOVER in _in_play_ids(state) else 160.0
        if cid == _CID_WAITRESS:
            # Energy tutor — strongest when Active still needs fuel and attach open
            e = feat["energy_on_active"]
            if state.energyAttached:
                return 45.0
            if e <= 0:
                return 158.0
            if e < 3:
                return 150.0
            return 40.0
        if cid == _CID_LILLIE:
            hand_n = len(_me(state).hand or [])
            # Early: refill. Mid prize-race with thin hand: still strong.
            # Fat hand: defer (do not crowd out Boss / attack setup).
            if feat["my_prizes"] >= 6 and hand_n <= 5:
                return 145.0
            if hand_n <= 3:
                return 135.0
            if feat["my_prizes"] <= 4 and hand_n <= 4:
                return 125.0
            if hand_n >= 7:
                return 30.0
            return 85.0
        if cid == _CID_BOSS_ORDERS:
            # Gust — time when we can convert into damage/KO this turn
            opp = _opp(state)
            if not opp.bench:
                return 20.0
            e = feat["energy_on_active"]
            dmg = _best_active_attack_damage(state)
            opp_active_hp = feat["opp_hp"]
            # Prefer Boss when fueled and an attack exists; bump if gust enables better KO race
            if e >= 2 and dmg > 0:
                score_boss = 158.0
                # If current Active is healthy/tanky for opp, gust is more valuable
                if opp_active_hp < 900 and dmg < opp_active_hp:
                    score_boss += 8.0
                return score_boss
            if e >= 1:
                return 105.0
            return 70.0
        return 70.0

    if ct == 1:  # Item
        if cid == _CID_MEGA_SIGNAL:
            return 155.0 if not _hand_has(state, _CID_MEGA_ABOMASNOW) else 35.0
        if cid == _CID_ULTRA_BALL:
            hand_n = len(_me(state).hand or [])
            return 125.0 if hand_n >= 3 and not _hand_has(state, _CID_MEGA_ABOMASNOW) else 40.0
        if cid == _CID_NIGHT_STRETCHER:
            return 90.0
        if cid == _CID_SWITCH:
            return 70.0 if feat["my_hp_frac"] < 0.4 else 25.0
        return 65.0

    if ct == 2:  # Tool
        if cid == _CID_MAX_BELT:
            # +50 damage — attach when Active can attack soon
            return 120.0 if feat["energy_on_active"] >= 2 else 85.0
        return 55.0

    if ct == 4:  # Stadium
        return 50.0 if not state.stadiumPlayed else 5.0

    if ct == 6:
        return 45.0
    return 20.0


def _score_main_option(i: int, opt: Option, state: State, feat: dict[str, float]) -> float:
    """Joint MAIN-phase score — higher wins. END is intentionally low."""
    opp_hp = feat["opp_hp"]
    t = opt.type

    if t == OptionType.ATTACH:
        # Prefer Active; bench attach only if Active already fueled
        if opt.inPlayArea == AreaType.ACTIVE:
            base = 200.0
            # Extra urgency when Active needs energy for attacks
            if feat["energy_on_active"] < 3:
                base += 40.0
            return base
        # Bench: prefer Snover line / under-fueled attackers
        return 80.0 - (opt.inPlayIndex or 0) * 2.0

    if t == OptionType.EVOLVE:
        bonus = 180.0 if opt.inPlayArea == AreaType.ACTIVE else 140.0
        hc = _hand_card(state, opt.index) if opt.area == AreaType.HAND else None
        data = _card(hc.id) if hc else None
        if data:
            if data.megaEx or data.ex:
                bonus += 50.0
            if data.stage2:
                bonus += 30.0
            if hc and hc.id == _CID_MEGA_ABOMASNOW:
                bonus += 80.0  # win condition
            bonus += data.hp / 20.0
        return bonus

    if t == OptionType.PLAY:
        hc = _hand_card(state, opt.index)
        cid = hc.id if hc else None
        return _play_card_score(cid, state, feat)

    if t == OptionType.ABILITY:
        return 95.0

    if t == OptionType.ATTACK:
        dmg = _attack_dmg(opt.attackId)
        # Maximum Belt is already baked into printed? No — heuristic uses table damage.
        # Approximate tool bonus if Active has Max Belt attached.
        active = _active_pokemon(state)
        tool_bonus = 0.0
        if active and active.tools:
            if any(tc.id == _CID_MAX_BELT for tc in active.tools):
                tool_bonus = 50.0
        effective = dmg + tool_bonus
        lethal = opp_hp < 900 and effective >= opp_hp
        score = 170.0 + effective
        if lethal:
            # Prize race: KO is top priority
            prize_value = 80.0
            if active and (_card(active.id) and (_card(active.id).megaEx or _card(active.id).ex)):
                pass  # our KO of them is still good
            score = 400.0 + effective + prize_value
            if feat["my_prizes"] <= 2:
                score += 100.0  # close out game
        elif effective <= 0:
            score = 110.0  # effect attacks still beat END
        return score

    if t == OptionType.RETREAT:
        if state.retreated:
            return -50.0
        active = _active_pokemon(state)
        if active and active.maxHp > 0 and (active.hp / active.maxHp) < 0.35 and _me(state).bench:
            # Retreat away from KO range if opponent threatens
            return 160.0 if feat["my_hp_frac"] < 0.25 else 120.0
        return 25.0

    if t == OptionType.DISCARD:
        return 15.0

    if t == OptionType.END:
        # Strongly avoid END when anything productive exists (caller still compares).
        # Baseline value is low; gets tiny bump late if board is stuck.
        return 1.0 + min(feat["turn"], 20.0) * 0.1

    return 10.0


def choose_main(select: SelectData, state: State, rng: random.Random) -> list[int]:
    """
    Hybrid MAIN policy:
      1) Lethal ATTACK immediately (prize race)
      2) ATTACH to Active (or best bench)
      3) EVOLVE (Mega Abomasnow highest)
      4) High-value PLAY only (searchers / Waitress / Belt / thin-hand Lillie)
      5) ABILITY
      6) Best non-lethal ATTACK
      7) RETREAT if Active critically low
      8) END last
    Falls back to joint feature scores if unexpected option mix.
    """
    opts = select.option
    if not opts:
        return []
    feat = _board_features(state)
    opp_hp = feat["opp_hp"]

    # 1) Lethal attack
    attack_idxs = _indices_of(opts, OptionType.ATTACK)
    if attack_idxs:
        best_lethal = None
        best_lethal_score = -1.0
        best_any = None
        best_any_score = -1.0
        active = _active_pokemon(state)
        tool_bonus = 0.0
        if active and active.tools and any(tc.id == _CID_MAX_BELT for tc in active.tools):
            tool_bonus = 50.0
        for i in attack_idxs:
            dmg = _attack_dmg(opts[i].attackId) + tool_bonus
            if opp_hp < 900 and dmg >= opp_hp and dmg > best_lethal_score:
                best_lethal, best_lethal_score = i, dmg
            if dmg > best_any_score:
                best_any, best_any_score = i, dmg
        if best_lethal is not None:
            return [best_lethal]

    # 2) Attach
    attach_idxs = _indices_of(opts, OptionType.ATTACH)
    if attach_idxs:
        attach_idxs.sort(
            key=lambda i: (
                100.0 if opts[i].inPlayArea == AreaType.ACTIVE else 50.0 - (opts[i].inPlayIndex or 0)
            ),
            reverse=True,
        )
        return [attach_idxs[0]]

    # 3) Evolve
    evolve_idxs = _indices_of(opts, OptionType.EVOLVE)
    if evolve_idxs:
        def evolve_score(i: int) -> float:
            return _score_main_option(i, opts[i], state, feat)

        evolve_idxs.sort(key=evolve_score, reverse=True)
        return [evolve_idxs[0]]

    # 4) PLAY — prefer high-value trainers/Pokémon; still allow attack if play is weak
    play_idxs = _indices_of(opts, OptionType.PLAY)
    if play_idxs:
        scored_plays = [(i, _score_main_option(i, opts[i], state, feat)) for i in play_idxs]
        scored_plays.sort(key=lambda x: x[1], reverse=True)
        best_play, best_play_score = scored_plays[0]
        if best_play_score >= 100.0 or not attack_idxs:
            return [best_play]
        if best_play_score >= 60.0 and not attack_idxs:
            return [best_play]
        # Weak play while an attack exists → fall through to attack


    # 5) Ability
    ability_idxs = _indices_of(opts, OptionType.ABILITY)
    if ability_idxs:
        return [ability_idxs[0]]

    # 6) Attack (non-lethal)
    if attack_idxs:
        attack_idxs.sort(key=lambda i: _attack_dmg(opts[i].attackId), reverse=True)
        return [attack_idxs[0]]

    # 7) Retreat
    retreat_idxs = _indices_of(opts, OptionType.RETREAT)
    if retreat_idxs and not state.retreated:
        active = _active_pokemon(state)
        if active and active.maxHp > 0 and (active.hp / active.maxHp) < 0.35 and _me(state).bench:
            return [retreat_idxs[0]]

    # 8) END
    end_idxs = _indices_of(opts, OptionType.END)
    if end_idxs:
        return [end_idxs[0]]

    # Fallback: joint scores
    scored = [(i, _score_main_option(i, opts[i], state, feat)) for i in range(len(opts))]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [scored[0][0]]


def evaluate_state(state: State | None, root_player: int | None = None) -> float:
    """Leaf evaluation (higher = better for root_player; defaults to state.yourIndex)."""
    if state is None:
        return 0.0
    perspective = state.yourIndex if root_player is None else root_player
    if state.result >= 0:
        if state.result == perspective:
            return 1e6
        if state.result == 2:
            return 0.0
        return -1e6

    me = state.players[perspective]
    opp = state.players[1 - perspective]
    my_prizes = _prizes_left(me)
    opp_prizes = _prizes_left(opp)
    score = 0.0
    # Prize race: taken prizes primary; late-game lead worth slightly more
    taken_me = 6.0 - my_prizes
    taken_opp = 6.0 - opp_prizes
    prize_scale = 120.0 + (8.0 if min(my_prizes, opp_prizes) <= 3 else 0.0)
    score += taken_me * prize_scale
    score -= taken_opp * prize_scale
    # Closing / desperation: being ahead with few prizes left is huge
    if my_prizes <= 2:
        score += taken_me * 15.0
    if opp_prizes <= 2 and taken_opp > taken_me:
        score -= 35.0

    active = me.active[0] if me.active and me.active[0] is not None else None
    if active:
        score += active.hp * 0.4
        n_en = len(active.energies)
        score += n_en * 18.0
        # Soft attack-readiness: 2+ energy typically enables Mega/Kyogre lines
        if n_en >= 2:
            score += 14.0
        if n_en >= 3:
            score += 8.0
        data = _card(active.id)
        if data and (data.megaEx or data.ex):
            score += 80.0
        if active.maxHp > 0 and (active.hp / active.maxHp) < 0.3:
            score -= 25.0
    opp_active = opp.active[0] if opp.active and opp.active[0] is not None else None
    if opp_active is not None:
        score += (300.0 - opp_active.hp) * 0.3
        # Pressure when we are fueled and opp Active is wounded
        if active and len(active.energies) >= 2 and opp_active.hp <= 180:
            score += 22.0
        if opp_active.hp <= 60:
            score += 18.0
    score += len(me.bench) * 8.0
    score -= len(opp.bench) * 6.0
    # Hand as resource: thin mid/late is risky; huge hand early is fine
    hand_n = len(me.hand) if me.hand else 0
    if my_prizes <= 4 and hand_n <= 2:
        score -= 18.0
    elif hand_n >= 1:
        score += min(hand_n, 5) * 2.0
    if me.paralyzed or me.asleep:
        score -= 40.0
    # Prefer still being the one to act (tempo) when it's our select
    if state.yourIndex == perspective:
        score += 12.0
    # Unused supporter with board pressure still latent value (search leaf only)
    if (not state.supporterPlayed) and hand_n >= 1 and active and len(active.energies) >= 2:
        score += 6.0
    return score


def choose_cardish(select: SelectData, state: State, rng: random.Random) -> list[int]:
    opts = select.option
    idxs = list(range(len(opts)))
    if not idxs:
        return []

    ctx = select.context
    st = select.type

    if st == SelectType.ATTACK or ctx in (SelectContext.ATTACK, SelectContext.DISABLE_ATTACK):
        scored = [(i, _attack_dmg(opts[i].attackId)) for i in idxs]
        scored.sort(key=lambda x: x[1], reverse=True)
        return _fill_to_min([scored[0][0]], idxs, select, rng)

    if ctx in (
        SelectContext.DAMAGE,
        SelectContext.DAMAGE_COUNTER,
        SelectContext.DAMAGE_COUNTER_ANY,
    ):
        scored = []
        for i in idxs:
            o = opts[i]
            pidx = o.playerIndex if o.playerIndex is not None else -1
            prefer = 100.0 if pidx == (1 - state.yourIndex) else 0.0
            if o.area == AreaType.ACTIVE:
                prefer += 50.0
            scored.append((i, prefer))
        scored.sort(key=lambda x: x[1], reverse=True)
        k = _clamp_count(select, select.maxCount)
        return _fill_to_min([i for i, _ in scored[:k]], idxs, select, rng)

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
        return _fill_to_min([i for i, _ in scored[:k]], idxs, select, rng)

    if ctx in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
        scored = [(i, _score_pokemon_card_option(opts[i], select, state)) for i in idxs]
        scored.sort(key=lambda x: x[1], reverse=True)
        return _fill_to_min([scored[0][0]], idxs, select, rng)

    if ctx in (
        SelectContext.TO_HAND,
        SelectContext.LOOK,
        SelectContext.EVOLVES_TO,
        SelectContext.TO_FIELD,
        SelectContext.TO_BENCH,
    ):
        # Prefer Mega Abomasnow / search targets
        scored = []
        for i in idxs:
            cid = _resolve_option_card_id(opts[i], select, state)
            s = _score_pokemon_card_option(opts[i], select, state)
            if cid == _CID_MEGA_ABOMASNOW:
                s += 200.0
            elif cid == _CID_WATER_ENERGY:
                s += 80.0
            elif cid in (_CID_SNOVER, _CID_KYOGRE):
                s += 40.0
            scored.append((i, s))
        scored.sort(key=lambda x: x[1], reverse=True)
        k = _clamp_count(select, select.maxCount if select.minCount > 0 else min(select.maxCount, 1))
        if select.minCount == 0 and select.maxCount > 0:
            good = [i for i, s in scored if s > 0]
            return good[: min(select.maxCount, max(1, len(good)))]
        return _fill_to_min([i for i, _ in scored[:k]], idxs, select, rng)

    if ctx in (
        SelectContext.DISCARD,
        SelectContext.DISCARD_ENERGY_CARD,
        SelectContext.DISCARD_TOOL_CARD,
        SelectContext.DISCARD_CARD_OR_ATTACHED_CARD,
        SelectContext.DISCARD_ENERGY,
    ):
        k = select.minCount
        if select.minCount == 0 and select.maxCount > 0:
            return []
        chosen = idxs[:k] if k > 0 else idxs[:1]
        return _fill_to_min(chosen, idxs, select, rng)

    # Attach-to: prefer Active
    if ctx in (SelectContext.ATTACH_TO, SelectContext.ATTACH_FROM):
        scored = []
        for i in idxs:
            o = opts[i]
            prefer = 50.0
            if o.area == AreaType.ACTIVE or o.inPlayArea == AreaType.ACTIVE:
                prefer += 100.0
            scored.append((i, prefer))
        scored.sort(key=lambda x: x[1], reverse=True)
        k = _clamp_count(select, select.maxCount)
        return _fill_to_min([i for i, _ in scored[:k]], idxs, select, rng)

    scored = [(i, _score_pokemon_card_option(opts[i], select, state)) for i in idxs]
    scored.sort(key=lambda x: x[1], reverse=True)
    k = _clamp_count(select, select.maxCount if select.minCount > 0 else min(select.maxCount, 1))
    if select.minCount == 0 and select.maxCount > 0:
        good = [i for i, s in scored if s > 0]
        return good[:1]
    return _fill_to_min([i for i, _ in scored[:k]], idxs, select, rng)


def choose_special_condition(select: SelectData, rng: random.Random) -> list[int]:
    opts = select.option
    idxs = list(range(len(opts)))
    if not idxs:
        return []
    priority = {3: 50, 2: 40, 4: 30, 1: 20, 0: 10}
    if select.context == SelectContext.AFFECT_SPECIAL_CONDITION:
        scored = []
        for i in idxs:
            sc = opts[i].specialConditionType
            scored.append((i, priority.get(int(sc) if sc is not None else -1, 0)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return _fill_to_min([scored[0][0]], idxs, select, rng)
    return _fill_to_min([idxs[0]], idxs, select, rng)


def choose_action(select: SelectData, state: State | None, rng: random.Random) -> list[int]:
    """Shared decision core (also used by search agent fallback)."""
    opts = select.option
    if not opts or select.maxCount == 0:
        return []

    st = select.type
    ctx = select.context

    if st == SelectType.YES_NO:
        return choose_yes_no(select, state, rng)
    if st == SelectType.COUNT:
        return choose_count(select, rng)
    if st == SelectType.MAIN or ctx == SelectContext.MAIN:
        if state is None:
            return _sample_k(list(range(len(opts))), _clamp_count(select, 1), rng)
        return choose_main(select, state, rng)
    if ctx == SelectContext.SETUP_ACTIVE_POKEMON and state is not None:
        return choose_setup_active(select, state, rng)
    if ctx == SelectContext.SETUP_BENCH_POKEMON and state is not None:
        return choose_setup_bench(select, state, rng)
    if st == SelectType.SPECIAL_CONDITION:
        return choose_special_condition(select, rng)
    if state is not None:
        return choose_cardish(select, state, rng)
    k = _clamp_count(select, select.maxCount)
    return _sample_k(list(range(len(opts))), k, rng)


_rng = random.Random()
_OUR_DECK: list[int] | None = None


def _visible_card_ids(state: State) -> list[int]:
    """Collect all card IDs we can see (ours + opp public zones)."""
    ids: list[int] = []
    for pl in state.players:
        if pl.hand:
            ids.extend(c.id for c in pl.hand)
        if pl.active:
            for p in pl.active:
                if p is None:
                    continue
                ids.append(p.id)
                ids.extend(c.id for c in p.energyCards)
                ids.extend(c.id for c in p.tools)
                ids.extend(c.id for c in p.preEvolution)
        for p in pl.bench:
            ids.append(p.id)
            ids.extend(c.id for c in p.energyCards)
            ids.extend(c.id for c in p.tools)
            ids.extend(c.id for c in p.preEvolution)
        ids.extend(c.id for c in pl.discard)
        if pl.prize:
            for c in pl.prize:
                if c is not None:
                    ids.append(c.id)
    if state.stadium:
        ids.extend(c.id for c in state.stadium)
    if state.looking:
        for c in state.looking:
            if c is not None:
                ids.append(c.id)
    return ids


def _basic_pokemon_ids() -> list[int]:
    return [c.cardId for c in all_card_data() if c.basic and int(c.cardType) == 0]


def _fill_hidden(
    obs: Observation,
    decklist: list[int],
    rng: random.Random,
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int]]:
    """
    Stochastic hidden-info fill consistent with zone counts.
    Mirror-ish prior from our decklist; shuffle pool per sample; pad with energy/basics.
    """
    state = obs.current
    assert state is not None
    me = _me(state)
    opp = _opp(state)

    remaining = list(decklist)
    visible = _visible_card_ids(state)
    rem_counts = Counter(remaining)
    for cid in visible:
        if rem_counts[cid] > 0:
            rem_counts[cid] -= 1
    pool: list[int] = []
    for cid, n in rem_counts.items():
        pool.extend([cid] * n)
    basics = _basic_pokemon_ids()
    pad_basic = basics[0] if basics else _CID_KYOGRE
    while len(pool) < 120:
        pool.append(_CID_WATER_ENERGY if len(pool) % 3 else pad_basic)
    rng.shuffle(pool)

    def take(n: int, prefer_basic: bool = False) -> list[int]:
        out: list[int] = []
        if n <= 0:
            return out
        if prefer_basic:
            for i, cid in enumerate(pool):
                data = _card(cid)
                if data and data.basic:
                    out.append(pool.pop(i))
                    break
            while len(out) < 1 and prefer_basic:
                out.append(pad_basic)
        while len(out) < n:
            if pool:
                out.append(pool.pop())
            else:
                out.append(_CID_WATER_ENERGY)
        return out

    your_prize: list[int] = []
    if me.prize:
        for c in me.prize:
            if c is not None:
                your_prize.append(c.id)
            else:
                your_prize.extend(take(1))

    your_deck = take(me.deckCount)

    opp_prize: list[int] = []
    if opp.prize:
        for c in opp.prize:
            if c is not None:
                opp_prize.append(c.id)
            else:
                opp_prize.extend(take(1))

    opp_deck = take(opp.deckCount, prefer_basic=(state.turn <= 0))
    if state.turn <= 0 and not any((_card(c) and _card(c).basic) for c in opp_deck):
        if opp_deck:
            opp_deck[0] = pad_basic
        else:
            opp_deck = [pad_basic]

    opp_hand = take(opp.handCount)
    if state.turn <= 0 and opp.handCount > 0:
        if not any((_card(c) and _card(c).basic) for c in opp_hand + opp_deck):
            opp_hand[0] = pad_basic

    opp_active: list[int] = []
    if opp.active and len(opp.active) > 0 and opp.active[0] is None:
        opp_active = [pad_basic]

    return your_deck, your_prize, opp_deck, opp_prize, opp_hand, opp_active


def _candidate_actions(select: SelectData, state: State | None, rng: random.Random) -> list[list[int]]:
    """Top heuristic action + a few alternatives for beam root."""
    opts = select.option
    if not opts:
        return [[]]

    primary = choose_action(select, state, rng)
    cands: list[list[int]] = [primary]

    # MAIN: also try other high-priority singleton options
    if (select.type == SelectType.MAIN or select.context == SelectContext.MAIN) and state is not None:
        feat = _board_features(state)
        scored = [(i, _score_main_option(i, opts[i], state, feat)) for i in range(len(opts))]
        scored.sort(key=lambda x: x[1], reverse=True)
        for i, _ in scored[:_SEARCH_BRANCH]:
            a = [i]
            if a not in cands:
                cands.append(a)
    else:
        # Diversify single-index picks
        if select.maxCount == 1 and select.minCount <= 1:
            for i in range(min(len(opts), _SEARCH_BRANCH)):
                a = [i]
                if a not in cands:
                    cands.append(a)

    return cands[:_SEARCH_BRANCH]


def _auto_policy(select: SelectData, state: State | None, rng: random.Random) -> list[int]:
    return choose_action(select, state, rng)


def _plan_value(
    search_state,
    rng: random.Random,
    deadline: float,
    depth_left: int,
    root_player: int,
) -> float:
    """
    Stage-7 lite planner.
    - Our turn: expand top candidates (expectimax max).
    - Opponent / forced: single heuristic step.
    Leaf scores always use fixed root_player.
    """
    obs = search_state.observation
    cur = obs.current
    if cur is not None and cur.result >= 0:
        return evaluate_state(cur, root_player)
    if depth_left <= 0 or time.time() > deadline:
        return evaluate_state(cur, root_player)
    if obs.select is None or not obs.select.option:
        return evaluate_state(cur, root_player)

    select = obs.select
    state = cur
    assert state is not None
    our_turn = state.yourIndex == root_player
    expand = (
        _SEARCH_EXPAND_OUR_TURNS
        and our_turn
        and depth_left >= 2
        and len(select.option) > 1
        and (select.type == SelectType.MAIN or select.context == SelectContext.MAIN)
        and time.time() + 0.03 < deadline
    )

    if expand:
        # Narrow expand so multi-det still gets several full root samples.
        cands = _candidate_actions(select, state, rng)[:3]
        best = -1e18
        any_ok = False
        for action in cands:
            if time.time() > deadline:
                break
            try:
                nxt = search_step(search_state.searchId, action)
            except Exception:
                continue
            try:
                v = _plan_value(nxt, rng, deadline, depth_left - 1, root_player)
                if v > best:
                    best = v
                any_ok = True
            finally:
                try:
                    search_release(nxt.searchId)
                except Exception:
                    pass
        if any_ok:
            return best
        return evaluate_state(cur, root_player)

    action = _auto_policy(select, state, rng)
    try:
        nxt = search_step(search_state.searchId, action)
    except Exception:
        return evaluate_state(cur, root_player)
    try:
        return _plan_value(nxt, rng, deadline, depth_left - 1, root_player)
    finally:
        try:
            search_release(nxt.searchId)
        except Exception:
            pass


def _score_root_actions(
    obs: Observation,
    decklist: list[int],
    cands: list[list[int]],
    root_player: int,
    rng: random.Random,
    deadline: float,
) -> dict[tuple[int, ...], list[float]]:
    """Evaluate candidates under one determinization; returns per-action score samples."""
    scores: dict[tuple[int, ...], list[float]] = {tuple(a): [] for a in cands}
    try:
        yd, yp, od, op, oh, oa = _fill_hidden(obs, decklist, rng)
        root = search_begin(
            obs,
            your_deck=yd,
            your_prize=yp,
            opponent_deck=od,
            opponent_prize=op,
            opponent_hand=oh,
            opponent_active=oa,
            manual_coin=False,
        )
    except Exception:
        try:
            search_end()
        except Exception:
            pass
        return scores

    try:
        for action in cands:
            if time.time() > deadline:
                break
            key = tuple(action)
            try:
                child = search_step(root.searchId, action)
            except Exception:
                continue
            try:
                score = _plan_value(child, rng, deadline, _SEARCH_DEPTH - 1, root_player)
                scores[key].append(score)
            finally:
                try:
                    search_release(child.searchId)
                except Exception:
                    pass
    finally:
        try:
            search_release(root.searchId)
        except Exception:
            pass
        try:
            search_end()
        except Exception:
            pass
    return scores


def search_choose(obs: Observation, decklist: list[int], rng: random.Random) -> list[int] | None:
    """
    Multi-determinization root search + short rollouts. None => heuristic fallback.
    Aggregates mean score across fills and soft-votes which action wins each det.
    Only overrides heuristic when combined score clears a margin.
    """
    select = obs.select
    state = obs.current
    if select is None or state is None:
        return None
    if not obs.search_begin_input:
        return None
    if len(select.option) <= 1:
        return None
    if len(select.option) > _SEARCH_MAX_OPTIONS:
        return None
    interesting = (
        select.type == SelectType.MAIN
        or select.context == SelectContext.MAIN
        or select.context
        in (
            SelectContext.SETUP_ACTIVE_POKEMON,
            SelectContext.SWITCH,
            SelectContext.TO_ACTIVE,
            SelectContext.ATTACK,
        )
    )
    if not interesting:
        return None

    # Freeze perspective at search root — do not follow shifting yourIndex in leaves.
    root_player = state.yourIndex
    heur = choose_action(select, state, rng)
    deadline = time.time() + _SEARCH_TIME_BUDGET_S
    cands = _candidate_actions(select, state, rng)
    if heur not in cands:
        cands = [heur] + cands

    agg: dict[tuple[int, ...], list[float]] = {tuple(a): [] for a in cands}
    votes: Counter[tuple[int, ...]] = Counter()
    dets_done = 0
    while dets_done < _SEARCH_DETERMINIZATIONS and time.time() < deadline:
        sample = _score_root_actions(obs, decklist, cands, root_player, rng, deadline)
        det_best_key: tuple[int, ...] | None = None
        det_best_score = -1e18
        for key, vals in sample.items():
            if not vals:
                continue
            agg[key].extend(vals)
            # One score sample per action per det (mean if multiple, usually one).
            s = sum(vals) / len(vals)
            # Prefer heuristic on ties within a determinization.
            if key == tuple(heur):
                s += 0.5
            if s > det_best_score:
                det_best_score = s
                det_best_key = key
        if det_best_key is not None:
            votes[det_best_key] += 1
        dets_done += 1
        if time.time() + 0.08 >= deadline:
            break

    if not any(agg.values()):
        return None

    def avg(key: tuple[int, ...]) -> float:
        vals = agg.get(key) or []
        if not vals:
            return -1e18
        return sum(vals) / len(vals)

    total_votes = sum(votes.values()) or 1
    heur_key = tuple(heur)
    heur_score = avg(heur_key) + 12.0 * (votes.get(heur_key, 0) / total_votes)
    best_action = heur
    best_score = heur_score + 1.0  # slight tie-break toward heuristic
    for action in cands:
        key = tuple(action)
        if not agg.get(key):
            continue
        # Mean value + soft vote bonus for actions that win many determinizations.
        score = avg(key) + 12.0 * (votes.get(key, 0) / total_votes)
        if action == heur:
            score += 1.0
        if score > best_score:
            best_score = score
            best_action = action

    margin = _SEARCH_OVERRIDE_MARGIN
    # Strong consensus across fills: allow a slightly smaller override margin.
    if best_action != heur and votes.get(tuple(best_action), 0) >= max(3, (dets_done + 1) // 2 + 1):
        margin = max(10.0, margin - 6.0)
    if best_action != heur and best_score < heur_score + margin:
        return heur
    return best_action


def agent(obs_dict: dict) -> list[int]:
    global _OUR_DECK
    obs: Observation = to_observation_class(obs_dict)
    if obs.select is None:
        _OUR_DECK = read_deck_csv()
        return _OUR_DECK

    if _OUR_DECK is None:
        try:
            _OUR_DECK = read_deck_csv()
        except Exception:
            _OUR_DECK = [_CID_WATER_ENERGY] * 60

    # Try search-assisted choice; fall back to heuristic
    try:
        choice = search_choose(obs, _OUR_DECK, _rng)
        if choice is not None:
            return choice
    except Exception:
        try:
            search_end()
        except Exception:
            pass

    return choose_action(obs.select, obs.current, _rng)
