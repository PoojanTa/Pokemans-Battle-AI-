"""
v5 ISMCTS agent for Pokemon TCG AI Battle (cabt) — Step-Change Plan.

Forked from agents/v4 with critical corrections:
  1. Minimax/Adversarial Tree Traversal: Opponent nodes in PUCT select actions that MINIMIZE root player's score.
  2. Prior-Ranked Non-Root Expansion: Non-root expansions sort candidate actions by heuristic prior.
  3. Calibrated Value Squashing: tanh(raw / 800.0) preserves prize-lead separation.
  4. Root Heuristic Guard: Max-visits selection requires visit-share / Q-advantage to override heuristic anchor.
  5. Full Production Budget (15.0s max, ~600s total overage) with fallback to v3 expectimax and heuristic.

Entry point: agent(obs_dict) -> list[int]

Safety: every decision path falls back to a legal heuristic pick; search errors
never propagate. Single-threaded (cg is not thread-safe).
"""

from __future__ import annotations

import math
import os
import random
import time
import unicodedata
from collections import Counter
from functools import lru_cache
from typing import Iterable

from cg.api import (
    AreaType,
    CardData,
    EnergyType,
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

# ---------------------------------------------------------------- search knobs

# Retained for expectimax fallback (v3 policy).
_SEARCH_DEPTH = 2
_SEARCH_BRANCH = 5
_SEARCH_MAX_OPTIONS = 64
_SEARCH_DETERMINIZATIONS = 12
_SEARCH_OVERRIDE_MARGIN = 18.0

# ISMCTS (primary decision procedure).
_ISMCTS_C_PUCT = 1.4
_ISMCTS_ROLLOUT_PLIES = 0  # 0 = direct evaluate_state leaf (report fallback b)
_ISMCTS_SIM_CAP = 20000
_ISMCTS_MIN_SIMS = 120  # below this, fall back to expectimax
_ISMCTS_BRANCH = 8  # root/expansion candidate cap from heuristic priors
_ISMCTS_LOG_ENV = "CABT_ISMCTS_LOG"
_ISMCTS_ROLLOUT_ENV = "CABT_ISMCTS_ROLLOUT"

# Adaptive time budget.
_BUDGET_RESERVE_S = 60.0
_BUDGET_HORIZON = 70.0
_BUDGET_MIN_S = 0.15
_BUDGET_MAX_S = 15.0  # Claim the unused overage
_BUDGET_CAP_ENV = "CABT_BUDGET_CAP"


def _budget_cap() -> float:
    raw = os.environ.get(_BUDGET_CAP_ENV)
    if not raw:
        return _BUDGET_MAX_S
    try:
        return max(0.05, float(raw))
    except ValueError:
        return _BUDGET_MAX_S


def _time_budget(obs_dict: dict) -> float:
    remaining = obs_dict.get("remainingOverageTime")
    if not isinstance(remaining, (int, float)) or remaining <= 0:
        return min(0.6, _budget_cap())
    usable = float(remaining) - _BUDGET_RESERVE_S
    if usable <= 0:
        return _BUDGET_MIN_S
    budget = usable / _BUDGET_HORIZON
    return max(_BUDGET_MIN_S, min(budget, _budget_cap()))


def _rollout_plies() -> int:
    raw = os.environ.get(_ISMCTS_ROLLOUT_ENV)
    if not raw:
        return _ISMCTS_ROLLOUT_PLIES
    try:
        return max(0, int(raw))
    except ValueError:
        return _ISMCTS_ROLLOUT_PLIES


# ------------------------------------------------------------- card & attack metadata

@lru_cache(maxsize=1)
def _card_map() -> dict[int, CardData]:
    try:
        return {c.cardId: c for c in all_card_data()}
    except Exception:
        return {}


def _card_info(card_id: int | None) -> CardData | None:
    if card_id is None:
        return None
    return _card_map().get(card_id)


@lru_cache(maxsize=1)
def _attack_map() -> dict[int, object]:
    try:
        return {a.attackId: a for a in all_attack()}
    except Exception:
        return {}


def _attack_info(attack_id: int | None):
    if attack_id is None:
        return None
    return _attack_map().get(attack_id)


def _attack_dmg(attack_id: int | None) -> int:
    a = _attack_info(attack_id)
    return 0 if a is None else getattr(a, "damage", 0)


def _weakness_multiplier(attacker_card_id: int | None, defender_card_id: int | None) -> tuple[float, int]:
    if attacker_card_id is None or defender_card_id is None:
        return (1.0, 0)
    ac = _card_info(attacker_card_id)
    dc = _card_info(defender_card_id)
    if ac is None or dc is None:
        return (1.0, 0)
    mult, flat = 1.0, 0
    if dc.weakness is not None and ac.energyType is not None and int(dc.weakness) == int(ac.energyType):
        mult = 2.0
    if dc.resistance is not None and ac.energyType is not None and int(dc.resistance) == int(ac.energyType):
        flat = -30
    return (mult, flat)


def _effective_damage(attack_id: int | None, state: State) -> int:
    base = _attack_dmg(attack_id)
    if base <= 0:
        return base
    my_idx = state.yourIndex
    opp_idx = 1 - my_idx
    ps_me = state.players[my_idx]
    ps_opp = state.players[opp_idx]

    me_active_id = ps_me.active[0].id if (ps_me.active and ps_me.active[0]) else None
    opp_active_id = ps_opp.active[0].id if (ps_opp.active and ps_opp.active[0]) else None

    mult, flat = _weakness_multiplier(me_active_id, opp_active_id)
    dmg = float(base) * mult + flat
    return int(max(0.0, dmg))


def _card_type_name(card_id: int | None) -> str:
    info = _card_info(card_id)
    if not info:
        return ""
    return str(info.cardType.name if hasattr(info.cardType, "name") else info.cardType)


# ------------------------------------------------------------- deck loading

def _deck_candidates() -> list[str]:
    cands = ["deck.csv", "/kaggle_simulations/agent/deck.csv"]
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        cands.insert(0, os.path.join(here, "deck.csv"))
    except NameError:
        pass
    return cands


def read_deck_csv() -> list[int]:
    for path in _deck_candidates():
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    lines = [line.strip() for line in f if line.strip()]
                if len(lines) >= 60:
                    return [int(lines[i]) for i in range(60)]
            except Exception:
                pass
    # Fallback to a standard Water-Mega deck if file is missing
    fallback = [
        1158, 1158, 721, 721, 722, 722, 722, 722, 723, 723,
        1145, 1145, 1205, 1205, 1227, 1227, 1235, 1235, 1182, 1182,
    ] + [3] * 40
    return fallback[:60]


# -------------------------------------------------------- text normalization

def _norm_str(s: str | None) -> str:
    if not s:
        return ""
    return unicodedata.normalize("NFKD", s).encode("ASCII", "ignore").decode("ascii").lower().strip()


# -------------------------------------------------------- heuristic scoring

def _score_main_option(
    idx: int, opt: Option, state: State, feat: dict
) -> float:
    t = opt.type
    if t == OptionType.END:
        if feat["my_active_hp"] <= 0 and feat["my_bench_count"] > 0:
            return -9999.0
        if feat["can_attack_this_turn"] and feat["my_active_fueled"]:
            return -500.0
        return -50.0

    if t == OptionType.ATTACK:
        attack_id = getattr(opt, "attackId", None)
        dmg = _effective_damage(attack_id, state)
        opp_hp = feat.get("opp_active_hp", 0)
        if opp_hp > 0 and dmg >= opp_hp:
            return 10000.0 + dmg
        return 1000.0 + dmg

    if t == OptionType.EVOLVE:
        return 500.0

    if t == OptionType.ATTACH:
        if opt.inPlayArea == AreaType.ACTIVE or (opt.inPlayArea == AreaType.BENCH and opt.inPlayIndex == 0):
            if not feat["my_active_fueled"]:
                return 400.0
            return 200.0
        return 150.0

    if t == OptionType.ABILITY:
        return 300.0

    if t == OptionType.PLAY:
        cid = opt.cardId
        info = _card_info(cid)
        if info:
            st = str(info.cardType.name if hasattr(info.cardType, "name") else info.cardType)
            if "SUPPORTER" in st:
                return 250.0
            if "ITEM" in st or "TOOL" in st:
                return 220.0
            if "POKEMON" in st:
                if feat["my_bench_count"] < feat["my_bench_max"]:
                    return 180.0
                return 10.0
        return 160.0

    if t == OptionType.RETREAT:
        if feat["my_active_hp"] > 0 and feat["my_active_hp"] <= 30 and feat["my_bench_count"] > 0:
            return 350.0
        return -100.0

    return 0.0


def _board_features(state: State) -> dict:
    me_idx = state.yourIndex
    opp_idx = 1 - me_idx
    ps_me = state.players[me_idx]
    ps_opp = state.players[opp_idx]

    my_prizes = len(ps_me.prize)
    opp_prizes = len(ps_opp.prize)

    my_active_hp = 0
    my_active_max_hp = 100
    my_active_fueled = False
    if ps_me.active and ps_me.active[0] is not None:
        p = ps_me.active[0]
        my_active_hp = p.hp
        my_active_max_hp = p.maxHp
        my_active_fueled = len(p.energies) >= 2

    opp_active_hp = 0
    opp_active_max_hp = 100
    if ps_opp.active and ps_opp.active[0] is not None:
        p = ps_opp.active[0]
        opp_active_hp = p.hp
        opp_active_max_hp = p.maxHp

    can_attack = False
    if state.turn >= 2 and not state.supporterPlayed:
        can_attack = True

    return {
        "my_prizes": my_prizes,
        "opp_prizes": opp_prizes,
        "my_active_hp": my_active_hp,
        "my_active_max_hp": my_active_max_hp,
        "my_active_fueled": my_active_fueled,
        "opp_active_hp": opp_active_hp,
        "opp_active_max_hp": opp_active_max_hp,
        "my_bench_count": len(ps_me.bench),
        "my_bench_max": ps_me.benchMax or 5,
        "can_attack_this_turn": can_attack,
    }


def choose_main(select: SelectData, state: State, rng: random.Random) -> list[int]:
    opts = select.option
    if not opts:
        return [0]
    feat = _board_features(state)
    scored: list[tuple[float, int]] = []
    for i, opt in enumerate(opts):
        s = _score_main_option(i, opt, state, feat)
        scored.append((s, i))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [scored[0][1]]


def choose_action(select: SelectData, state: State | None, rng: random.Random) -> list[int]:
    opts = select.option
    if not opts:
        return []
    n_opts = len(opts)
    min_c = max(1, select.minCount)
    max_c = min(n_opts, max(min_c, select.maxCount))

    if state is not None and (select.type == SelectType.MAIN or select.context == SelectContext.MAIN):
        return choose_main(select, state, rng)

    if select.context == SelectContext.SETUP_ACTIVE_POKEMON:
        return [0]
    if select.context == SelectContext.SETUP_BENCH_POKEMON:
        if select.minCount == 0:
            return []
        return list(range(min_c))

    if max_c == 1:
        return [0]

    return list(range(min_c))


# -------------------------------------------------- state leaf evaluation

def evaluate_state(state: State | None, root_player: int) -> float:
    if state is None:
        return 0.0
    if state.result >= 0:
        if state.result == root_player:
            return 100000.0
        elif state.result == (1 - root_player):
            return -100000.0
        return 0.0

    ps_root = state.players[root_player]
    ps_opp = state.players[1 - root_player]

    # Prizes remaining (fewer is better for us)
    root_prizes = len(ps_root.prize)
    opp_prizes = len(ps_opp.prize)
    prize_score = (6 - root_prizes) * 130.0 - (6 - opp_prizes) * 130.0

    # Active HP
    root_active_hp = ps_root.active[0].hp if (ps_root.active and ps_root.active[0]) else 0
    opp_active_hp = ps_opp.active[0].hp if (ps_opp.active and ps_opp.active[0]) else 0
    hp_score = (root_active_hp - opp_active_hp) * 0.5

    # Bench count
    bench_score = len(ps_root.bench) * 15.0 - len(ps_opp.bench) * 15.0

    # Hand count
    hand_score = (ps_root.handCount - ps_opp.handCount) * 5.0

    # Turn advantage
    turn_bonus = 12.0 if state.yourIndex == root_player else -12.0

    return prize_score + hp_score + bench_score + hand_score + turn_bonus


def _squash_value(raw: float) -> float:
    if raw >= 1e5:
        return 1.0
    if raw <= -1e5:
        return -1.0
    # Map raw evaluation smoothly to [-1.0, +1.0] using tanh(raw / 800.0)
    # 800.0 preserves distinct values across 2-4 prize lead swings.
    return math.tanh(raw / 800.0)


# -------------------------------------------------- determinization fill

def _opponent_prior() -> list[int]:
    # Generic plausible opponent deck pool (60 cards)
    # 10 basic pokemon + 15 trainers + 35 energies
    basics = [721, 722, 721, 722, 721, 722, 721, 722, 721, 722]
    trainers = [1145, 1205, 1227, 1235, 1182] * 3
    energies = [3] * 35
    return (basics + trainers + energies)[:60]


def _fill_hidden(obs: Observation, decklist: list[int], rng: random.Random) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int]]:
    state = obs.current
    if state is None:
        return ([], [], [], [], [], [])

    my_idx = state.yourIndex
    opp_idx = 1 - my_idx
    ps_me = state.players[my_idx]
    ps_opp = state.players[opp_idx]

    # My deck prediction: decklist minus visible cards
    my_deck_count = ps_me.deckCount
    my_prize_count = len(ps_me.prize)
    my_deck = decklist[:my_deck_count] if len(decklist) >= my_deck_count else (decklist + [3] * 60)[:my_deck_count]
    my_prize = decklist[my_deck_count:my_deck_count + my_prize_count] if len(decklist) >= (my_deck_count + my_prize_count) else [3] * my_prize_count

    # Opponent deck prediction
    opp_deck_count = ps_opp.deckCount
    opp_prize_count = len(ps_opp.prize)
    opp_hand_count = ps_opp.handCount

    opp_prior = _opponent_prior()
    rng.shuffle(opp_prior)

    opp_deck = opp_prior[:opp_deck_count]
    opp_prize = opp_prior[opp_deck_count:opp_deck_count + opp_prize_count]
    opp_hand = opp_prior[opp_deck_count + opp_prize_count:opp_deck_count + opp_prize_count + opp_hand_count]

    # Opponent active prediction
    opp_active = []
    if ps_opp.active and ps_opp.active[0] is None:
        opp_active = [721]  # Basic Pokemon fallback

    return (my_deck, my_prize, opp_deck, opp_prize, opp_hand, opp_active)


# ---------------------------------------------------- ISMCTS Tree Structures

class _ISNode:
    __slots__ = ("N", "W", "children", "untried", "priors", "expanded")

    def __init__(self) -> None:
        self.N: int = 0
        self.W: float = 0.0
        self.children: dict[tuple[int, ...], _ISNode] = {}
        self.untried: list[tuple[int, ...]] = []
        self.priors: dict[tuple[int, ...], float] = {}
        self.expanded: bool = False


def _action_prior(select: SelectData, state: State | None, action: list[int], rng: random.Random) -> float:
    if state is None or not action:
        return 0.05
    opts = select.option
    if select.type == SelectType.MAIN or select.context == SelectContext.MAIN:
        feat = _board_features(state)
        i = action[0]
        if 0 <= i < len(opts):
            raw = _score_main_option(i, opts[i], state, feat)
            return 0.05 + 0.95 / (1.0 + math.exp(-raw / 40.0))
    heur = choose_action(select, state, rng)
    if action == heur:
        return 1.0
    return max(0.05, 0.6 - 0.05 * action[0])


def _candidate_actions(select: SelectData, state: State | None, rng: random.Random) -> list[list[int]]:
    opts = select.option
    if not opts:
        return []
    if select.type == SelectType.MAIN or (state is not None and select.context == SelectContext.MAIN):
        feat = _board_features(state) if state is not None else {}
        scored = [(_score_main_option(i, opt, state, feat) if state else 0.0, [i]) for i, opt in enumerate(opts)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [a for _, a in scored[:_SEARCH_BRANCH]]
    heur = choose_action(select, state, rng)
    return [heur]


def _root_actions(select: SelectData, state: State | None, rng: random.Random, heur: list[int]) -> list[list[int]]:
    opts = select.option
    if not opts:
        return [heur]
    cands: list[list[int]] = []
    if select.maxCount == 1 and select.minCount <= 1:
        scored = [(_action_prior(select, state, [i], rng), [i]) for i in range(len(opts))]
        scored.sort(key=lambda x: x[0], reverse=True)
        cands = [a for _, a in scored[:_ISMCTS_BRANCH]]
    else:
        cands = _candidate_actions(select, state, rng)
    if heur not in cands:
        cands = [heur] + cands
    out: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for a in cands:
        k = tuple(a)
        if k not in seen:
            seen.add(k)
            out.append(a)
    return out[: max(_ISMCTS_BRANCH, 1)]


def _ensure_expanded(node: _ISNode, select: SelectData, state: State | None, rng: random.Random) -> None:
    if node.expanded:
        return
    if select is None or not select.option:
        node.expanded = True
        return

    # Non-root expansion: rank candidate actions by heuristic prior!
    actions = _candidate_actions(select, state, rng)
    if select.maxCount == 1 and select.minCount <= 1:
        for i in range(min(len(select.option), _ISMCTS_BRANCH)):
            a = [i]
            if a not in actions:
                actions.append(a)

    scored: list[tuple[float, tuple[int, ...]]] = []
    for a in actions:
        key = tuple(a)
        if key in node.children or key in {u for u in node.untried}:
            continue
        pr = _action_prior(select, state, a, rng)
        node.priors[key] = pr
        scored.append((pr, key))
    scored.sort(key=lambda x: x[0], reverse=True)
    node.untried = [k for _, k in scored]
    node.expanded = True


def _puct_select(node: _ISNode, is_root_player_turn: bool) -> tuple[int, ...]:
    """
    PUCT Selection with Minimax / Adversarial Tree Semantics:
    If is_root_player_turn is True, root wants to MAXIMIZE score (q_actor = q_root).
    If is_root_player_turn is False, opponent wants to MINIMIZE score (q_actor = -q_root).
    """
    best_key: tuple[int, ...] | None = None
    best_score = -1e18
    sqrt_n = math.sqrt(max(node.N, 1))

    for key, child in node.children.items():
        if child.N > 0:
            q_root = child.W / child.N
        else:
            q_root = 0.0

        q_actor = q_root if is_root_player_turn else -q_root
        prior = node.priors.get(key, 0.05)
        u = _ISMCTS_C_PUCT * prior * sqrt_n / (1.0 + child.N)
        score = q_actor + u

        if score > best_score:
            best_score = score
            best_key = key

    assert best_key is not None
    return best_key


def _rollout(
    search_state,
    rng: random.Random,
    deadline: float,
    plies_left: int,
    root_player: int,
) -> float:
    obs = search_state.observation
    cur = obs.current
    if cur is not None and cur.result >= 0:
        return _squash_value(evaluate_state(cur, root_player))
    if plies_left <= 0 or time.time() > deadline:
        return _squash_value(evaluate_state(cur, root_player))
    if obs.select is None or not obs.select.option:
        return _squash_value(evaluate_state(cur, root_player))

    try:
        action = choose_action(obs.select, cur, rng)
    except Exception:
        return _squash_value(evaluate_state(cur, root_player))
    try:
        nxt = search_step(search_state.searchId, action)
    except Exception:
        return _squash_value(evaluate_state(cur, root_player))
    try:
        return _rollout(nxt, rng, deadline, plies_left - 1, root_player)
    finally:
        try:
            search_release(nxt.searchId)
        except Exception:
            pass


def _ismcts_log(msg: str) -> None:
    if os.environ.get(_ISMCTS_LOG_ENV, "").strip() in ("1", "true", "yes"):
        print(f"[ismcts_v5] {msg}", flush=True)


def ismcts_choose(
    obs: Observation, decklist: list[int], rng: random.Random, budget_s: float
) -> list[int] | None:
    """
    Corrected Determinized ISMCTS v5 with Adversarial Semantics & Root Guard.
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
            SelectContext.SETUP_BENCH_POKEMON,
            SelectContext.SWITCH,
            SelectContext.TO_ACTIVE,
            SelectContext.TO_BENCH,
            SelectContext.TO_FIELD,
            SelectContext.TO_HAND,
            SelectContext.LOOK,
            SelectContext.EVOLVES_TO,
            SelectContext.ATTACK,
        )
    )
    if not interesting:
        return None

    root_player = state.yourIndex
    heur = choose_action(select, state, rng)
    root_actions = _root_actions(select, state, rng, heur)
    if len(root_actions) <= 1:
        return heur

    root = _ISNode()
    for a in root_actions:
        key = tuple(a)
        root.priors[key] = _action_prior(select, state, a, rng)
        root.untried.append(key)
    root.untried.sort(key=lambda k: root.priors.get(k, 0.0), reverse=True)
    root.expanded = True

    deadline = time.time() + budget_s
    t0 = time.time()
    sims = 0
    depth_max = 0
    failures = 0

    while sims < _ISMCTS_SIM_CAP and time.time() < deadline:
        if time.time() + 0.02 >= deadline:
            break
        path_nodes: list[_ISNode] = [root]
        path_keys: list[tuple[int, ...]] = []
        handles: list[int] = []
        depth = 0

        try:
            yd, yp, od, op, oh, oa = _fill_hidden(obs, decklist, rng)
            h = search_begin(
                obs,
                your_deck=yd,
                your_prize=yp,
                opponent_deck=od,
                opponent_prize=op,
                opponent_hand=oh,
                opponent_active=oa,
                manual_coin=False,
            )
            handles.append(h.searchId)
            cur_ss = h
            node = root

            # SELECT while fully expanded and no untried children.
            while (
                node.expanded
                and not node.untried
                and node.children
                and time.time() < deadline
            ):
                sobs = cur_ss.observation
                cur_player = sobs.current.yourIndex if (sobs.current is not None) else root_player
                is_root_turn = (cur_player == root_player)

                key = _puct_select(node, is_root_turn)
                try:
                    nxt = search_step(cur_ss.searchId, list(key))
                except Exception:
                    break
                handles.append(nxt.searchId)
                cur_ss = nxt
                node = node.children[key]
                path_nodes.append(node)
                path_keys.append(key)
                depth += 1

                sobs = cur_ss.observation
                if sobs.current is not None and sobs.current.result >= 0:
                    break
                if sobs.select is None or not sobs.select.option:
                    break
                _ensure_expanded(node, sobs.select, sobs.current, rng)

            # EXPAND one untried child if available.
            sobs = cur_ss.observation
            if (
                sobs.select is not None
                and sobs.select.option
                and (sobs.current is None or sobs.current.result < 0)
            ):
                if not node.expanded:
                    _ensure_expanded(node, sobs.select, sobs.current, rng)
                if node.untried and time.time() < deadline:
                    key = node.untried.pop(0)
                    try:
                        nxt = search_step(cur_ss.searchId, list(key))
                        handles.append(nxt.searchId)
                        cur_ss = nxt
                        child = _ISNode()
                        node.children[key] = child
                        node.priors.setdefault(key, 0.05)
                        path_nodes.append(child)
                        path_keys.append(key)
                        depth += 1
                    except Exception:
                        pass

            # ROLLOUT
            value = _rollout(
                cur_ss, rng, deadline, _rollout_plies(), root_player
            )

            # BACKUP
            for n in path_nodes:
                n.N += 1
                n.W += value
            sims += 1
            if depth > depth_max:
                depth_max = depth
        except Exception:
            failures += 1
            if failures >= 8 and sims == 0:
                break
        finally:
            for hid in reversed(handles):
                try:
                    search_release(hid)
                except Exception:
                    pass
            try:
                search_end()
            except Exception:
                pass

    used = time.time() - t0
    if root.children and sims >= _ISMCTS_MIN_SIMS:
        sorted_children = sorted(
            root.children.items(),
            key=lambda item: (item[1].N, item[1].W / max(item[1].N, 1)),
            reverse=True,
        )
        best_key, best_child = sorted_children[0]
        best_q = best_child.W / max(best_child.N, 1)

        # Conservative Root Guard against heuristic anchor
        heur_key = tuple(heur)
        if heur_key in root.children and best_key != heur_key:
            heur_child = root.children[heur_key]
            heur_q = heur_child.W / max(heur_child.N, 1)
            heur_n = heur_child.N
            best_n = best_child.N
            
            # Guard conditions:
            # 1. Best child must have at least 10% of total simulations (or >= 30 visits)
            min_visits = max(30, int(sims * 0.10))
            if best_n < min_visits:
                _ismcts_log(f"RootGuard: best_n={best_n} < min_visits={min_visits}, keeping heuristic {heur}")
                return heur
                
            # 2. If search shows best_key is clearly worse than heuristic (by > 0.08 Q-val), keep heuristic
            if heur_n >= 10 and best_q < heur_q - 0.08:
                _ismcts_log(f"RootGuard: best_q={best_q:.2f} < heur_q={heur_q:.2f} - 0.08, keeping heuristic {heur}")
                return heur

        _ismcts_log(
            f"choose={best_key} (sims={sims}, depth={depth_max}, "
            f"used={used*1000:.0f}ms, top_N={best_child.N})"
        )
        return list(best_key)

    _ismcts_log(f"fallback (sims={sims} < { _ISMCTS_MIN_SIMS })")
    return None


# ----------------------------------------------- expectimax fallback (v3)

def _score_root_actions(
    obs: Observation,
    decklist: list[int],
    cands: list[list[int]],
    rng: random.Random,
    budget_s: float,
) -> dict[tuple[int, ...], float]:
    scores: dict[tuple[int, ...], float] = {tuple(c): 0.0 for c in cands}
    counts: dict[tuple[int, ...], int] = {tuple(c): 0 for c in cands}
    votes: dict[tuple[int, ...], int] = {tuple(c): 0 for c in cands}

    deadline = time.time() + budget_s
    root_player = obs.current.yourIndex if obs.current else 0

    for _ in range(_SEARCH_DETERMINIZATIONS):
        if time.time() >= deadline:
            break
        try:
            yd, yp, od, op, oh, oa = _fill_hidden(obs, decklist, rng)
            h = search_begin(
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
            continue

        best_cand_val = -1e18
        best_cand_key = None

        try:
            for cand in cands:
                if time.time() >= deadline:
                    break
                try:
                    nxt = search_step(h.searchId, cand)
                except Exception:
                    continue
                try:
                    val = evaluate_state(nxt.observation.current, root_player)
                    key = tuple(cand)
                    scores[key] += val
                    counts[key] += 1
                    if val > best_cand_val:
                        best_cand_val = val
                        best_cand_key = key
                finally:
                    try:
                        search_release(nxt.searchId)
                    except Exception:
                        pass
            if best_cand_key is not None:
                votes[best_cand_key] += 1
        finally:
            try:
                search_release(h.searchId)
            except Exception:
                pass
            try:
                search_end()
            except Exception:
                pass

    total_votes = sum(votes.values())
    out: dict[tuple[int, ...], float] = {}
    for k in scores:
        cnt = counts[k]
        if cnt > 0:
            avg = scores[k] / cnt
            v_frac = votes[k] / total_votes if total_votes > 0 else 0.0
            out[k] = avg + (v_frac * 12.0)
        else:
            out[k] = -1e9
    return out


def _expectimax_choose(
    obs: Observation, decklist: list[int], rng: random.Random, budget_s: float
) -> list[int] | None:
    select = obs.select
    state = obs.current
    if select is None or state is None or not obs.search_begin_input:
        return None

    heur = choose_action(select, state, rng)
    cands = _candidate_actions(select, state, rng)
    if heur not in cands:
        cands = [heur] + cands
    if len(cands) <= 1:
        return heur

    scores = _score_root_actions(obs, decklist, cands, rng, budget_s)
    if not scores:
        return heur

    heur_key = tuple(heur)
    if heur_key in scores:
        scores[heur_key] += 1.0

    best_key = max(scores.keys(), key=lambda k: scores[k])
    best_score = scores[best_key]
    heur_score = scores.get(heur_key, -1e9)

    margin = _SEARCH_OVERRIDE_MARGIN
    if best_score < heur_score + margin:
        return heur

    return list(best_key)


def search_choose(
    obs: Observation, decklist: list[int], rng: random.Random, budget_s: float
) -> list[int]:
    """Primary decision procedure: v5 ISMCTS -> v3 Expectimax -> Heuristic."""
    select = obs.select
    state = obs.current
    if select is None or state is None:
        return []

    heur = choose_action(select, state, rng)
    try:
        res = ismcts_choose(obs, decklist, rng, budget_s)
        if res is not None:
            return res
    except Exception:
        try:
            search_end()
        except Exception:
            pass

    try:
        res = _expectimax_choose(obs, decklist, rng, max(0.05, budget_s * 0.5))
        if res is not None:
            return res
    except Exception:
        try:
            search_end()
        except Exception:
            pass

    return heur


# ------------------------------------------------------------- main entry point

_rng = random.Random()


def agent(obs_dict: dict) -> list[int]:
    """
    Main agent entry point for Pokemon TCG AI Battle Challenge.
    """
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        # Deck selection phase
        return read_deck_csv()

    decklist = read_deck_csv()
    budget = _time_budget(obs_dict)

    try:
        action = search_choose(obs, decklist, _rng, budget)
        if action:
            return action
    except Exception:
        pass

    try:
        return choose_action(obs.select, obs.current, _rng)
    except Exception:
        pass

    # Safety fallback
    opts = obs.select.option if obs.select else []
    if not opts:
        return [0]
    min_c = max(1, obs.select.minCount)
    max_c = min(len(opts), max(min_c, obs.select.maxCount))
    return list(range(min_c))
