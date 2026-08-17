"""
v7 ISMCTS agent for Pokemon TCG AI Battle (cabt).

Forked from agents/v6 (full v3 world model + corrected ISMCTS tree). v7 fixes
three defects that made the agent misplay its own deck's win conditions. All
three were invisible to the local gauntlet because every panel opponent shared
them; they are only visible against a foreign policy (see
experiments/probe_attacks.py).

  1. CONDITIONAL DAMAGE. The sample deck's two real attacks have printed
     damage 0 and compute their damage from card text:
        Hammer-lanche  (Mega Abomasnow ex, 2 energy) mill top 6, 100 per Basic
                       {W} Energy discarded  -> ~330 expected at 55% energy
        Riptide        (Kyogre, 1 energy) 20 per Basic {W} Energy in discard,
                       then recycles them back into the deck
     v6 read printed damage, scored both at 0, and therefore always played
     Frost Barrier (200 for 3 energy) and Swirling Waves (130 for 3 energy,
     self-discards 2). Measured: 8/8 and 6/6 wrong choices. v7 estimates text
     riders and probes ATTACK options through search_step for engine truth.

  2. DETERMINIZATION POISONING. _fill_hidden padded our own hidden-card pool up
     to 80 cards with Basic {G} Energy (`_fallback_energy_id()` returns card 1,
     Grass) before sampling the predicted deck. That diluted the modelled Water
     energy density from ~56% to ~36%, so every search rollout saw
     Hammer-lanche deal ~200 instead of ~330 and the search actively vetoed the
     correct attack. v7 pads from the real decklist's own composition.

  3. DECK-OUT BLINDNESS. Hammer-lanche mills 6 of our own cards per attack, so
     decking out is a live loss condition once (1) is fixed. v6 only penalised
     deckCount <= 2. v7 grades the penalty from 12 cards down.

Entry point: agent(obs_dict) -> list[int]

Safety: every decision path falls back to a legal heuristic pick; search errors
never propagate. Single-threaded (cg is not thread-safe).
"""

from __future__ import annotations

import math
import os
import random
import re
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
# Sentinel damage for "this attack knocks the defender out", used by the
# search_step probe so a KO always outranks any numeric estimate.
_LETHAL = 10_000
# Leave this much of the decision budget unspent when probing attacks, so the
# ISMCTS itself still gets time.
_PROBE_MIN_SLACK_S = 0.10
# A search_step probe costs a search_begin + a step, which is roughly what a
# whole batch of ISMCTS simulations costs. Measured: probing at a 0.5s
# per-decision budget cost 22.5 pp against `first` (45.0% vs 67.5%) purely by
# starving the tree. So probe only when the budget is comfortable, and never
# spend more than _PROBE_BUDGET_FRAC of it.
_PROBE_MIN_BUDGET_S = 2.0
_PROBE_BUDGET_FRAC = 0.10


def _flag(name: str, default: bool = True) -> bool:
    """One-factor ablation switch, e.g. CABT_V7_PROBE=0. Default on."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")

_ISMCTS_C_PUCT = 1.4
# Default 0 = direct evaluate_state leaf (report fallback b). Yields ≥500 sims
# at local caps; set CABT_ISMCTS_ROLLOUT=12 for choose_action rollouts.
_ISMCTS_ROLLOUT_PLIES = 0
_ISMCTS_SIM_CAP = 20000
_ISMCTS_MIN_SIMS = 120  # below this, fall back to expectimax
_ISMCTS_BRANCH = 8  # root/expansion candidate cap from heuristic priors
_ISMCTS_LOG_ENV = "CABT_ISMCTS_LOG"
# Local A/B: set CABT_ISMCTS_ROLLOUT=0 (leaf eval) or 2–4 for more sims/sec.
_ISMCTS_ROLLOUT_ENV = "CABT_ISMCTS_ROLLOUT"

# Adaptive time budget. The cabt env gives each agent ~600s of overage for the
# whole episode (actTimeout is 0). Spreading `remaining - RESERVE` over
# _BUDGET_HORIZON expected future decisions decays geometrically, so the budget
# can never be exhausted no matter how long the game runs.
_BUDGET_RESERVE_S = 60.0
_BUDGET_HORIZON = 70.0
_BUDGET_MIN_S = 0.15
_BUDGET_MAX_S = 15.0  # W1: claim the unused overage
# Local A/B runs set this to keep evaluation loops fast.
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
    return max(_BUDGET_MIN_S, min(_budget_cap(), usable / _BUDGET_HORIZON))


# ------------------------------------------------------------------ deck input

# Last-resort decklist if deck.csv cannot be read at all. It must be legal
# (>= 1 Basic Pokemon, <= 4 of any non-basic-energy name), otherwise
# battle_start rejects it and the episode is an immediate INVALID loss.
_EMERGENCY_DECK: tuple[int, ...] = (
    1158, 721, 721, 722, 722, 722, 722, 723, 723, 723, 723,
    1145, 1145, 1145, 1145, 1205, 1205, 1227, 1227, 1227, 1227,
    1235, 1235, 1235, 1235, 1182, 1182,
) + (3,) * 33


def _deck_candidates() -> list[str]:
    # Kaggle eval loads main.py via exec() -- __file__ is often undefined.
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


# ------------------------------------------------------------------ card meta


@lru_cache(maxsize=1)
def _card_by_id() -> dict[int, CardData]:
    return {c.cardId: c for c in all_card_data()}


@lru_cache(maxsize=1)
def _attack_by_id() -> dict[int, object]:
    return {a.attackId: a for a in all_attack()}


def _card(card_id: int | None) -> CardData | None:
    if card_id is None:
        return None
    return _card_by_id().get(card_id)


def _attack(attack_id: int | None):
    if attack_id is None:
        return None
    return _attack_by_id().get(attack_id)


def _attack_dmg(attack_id: int | None) -> int:
    a = _attack(attack_id)
    return 0 if a is None else a.damage


def _attack_cost(attack_id: int | None) -> int:
    a = _attack(attack_id)
    return 0 if a is None else len(a.energies)


@lru_cache(maxsize=None)
def _prize_value(card_id: int) -> int:
    """Prizes the opponent takes when this Pokemon is knocked out."""
    c = _card(card_id)
    if c is None:
        return 1
    if c.megaEx:
        return 3
    if c.ex:
        return 2
    return 1


@lru_cache(maxsize=None)
def _static_attack_damage(attack_id: int | None) -> int:
    """
    Board-free damage estimate, for the card-ranking tables that are cached per
    card id and have no state to look at.

    Without this, any attack whose damage comes from its text (Hammer-lanche,
    Riptide) ranks as 0 and the card that carries it is treated as a bad
    attacker. Deliberately conservative — `_effective_damage` is the accurate
    version used for actual decisions.
    """
    a = _attack(attack_id)
    if a is None:
        return 0
    printed = int(a.damage or 0)
    rider = _attack_rider(attack_id)
    kind = rider[0]
    if kind == "mill_energy":
        # n_top * per * assumed energy density of a deck built around it.
        return printed + int(rider[1] * rider[2] * 0.45)
    if kind in ("discard_energy_typed", "discard_energy_any"):
        return printed + rider[1] * 4
    if kind == "self_energy_typed":
        return printed + rider[3] * min(rider[1], 2)
    if kind == "self_energy_any":
        return printed + rider[1] * 2
    if kind == "coins":
        return printed + int(0.5 * rider[1] * rider[2])
    if kind == "bench_count":
        return printed + rider[1] * 2
    return printed


@lru_cache(maxsize=None)
def _best_attack(card_id: int) -> tuple[int, int]:
    """(damage, energy cost) of the highest-damage attack this Pokemon has."""
    c = _card(card_id)
    if c is None or not c.attacks:
        return (0, 0)
    best = (0, 0)
    for aid in c.attacks:
        a = _attack(aid)
        if a is None:
            continue
        dmg = _static_attack_damage(aid)
        if dmg > best[0]:
            best = (dmg, len(a.energies))
    return best


@lru_cache(maxsize=None)
def _min_attack_cost(card_id: int) -> int:
    c = _card(card_id)
    if c is None or not c.attacks:
        return 99
    costs = [len(_attack(aid).energies) for aid in c.attacks if _attack(aid) is not None]
    return min(costs) if costs else 99


@lru_cache(maxsize=None)
def _attacker_quality(card_id: int) -> float:
    """
    Deck-agnostic 'how good is this Pokemon as an attacker' score.
    Damage per energy, raw damage and HP, discounted by prizes given up.
    """
    c = _card(card_id)
    if c is None or int(c.cardType) != 0:
        return 0.0
    dmg, cost = _best_attack(card_id)
    if dmg <= 0:
        return c.hp * 0.15
    dpe = dmg / max(cost, 1)
    q = dmg * 0.55 + dpe * 0.35 + c.hp * 0.30
    q -= (_prize_value(card_id) - 1) * 22.0
    q -= c.retreatCost * 5.0
    return q


# ------------------------------------------------------- trainer classification

def _norm(text: str) -> str:
    """Lowercase and strip diacritics: card text writes 'Pokemon' as 'Pokémon'."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


_TAG_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("draw", ("draw a card", "draw 2", "draw 3", "draw 4", "draw 5", "draw 6",
              "draw 8", "draw cards until")),
    ("search_pokemon", ("search your deck for a pokemon", "search your deck for up to",
                        "search your deck for a basic", "put them onto your bench",
                        "search your deck for an evolution",
                        "search your deck for a mega evolution", "search your deck for a tera")),
    ("search_trainer", ("search your deck for a trainer", "search your deck for a supporter",
                        "search your deck for a stadium", "reveal a supporter card",
                        "reveal any number of supporter cards")),
    ("energy_accel", ("attach a basic energy", "attach it to", "attach the other to",
                      "attach a basic energy card from your discard")),
    ("energy_search", ("search your deck for a basic energy", "search your deck for up to 2 basic energy",
                       "basic energy cards from your discard pile into your hand")),
    ("gust", ("switch in 1 of your opponent", "switch out your opponent")),
    ("switch_self", ("switch your active pokemon with 1 of your benched",)),
    ("heal", ("heal ",)),
    ("recover", ("from your discard pile into your hand", "put a pokemon or a basic energy card")),
    ("disrupt", ("your opponent discards", "you discard up to 2 item", "shuffles their hand")),
)


@lru_cache(maxsize=None)
def _tags(card_id: int) -> frozenset[str]:
    c = _card(card_id)
    if c is None:
        return frozenset()
    text = _norm(" ".join((s.name or "") + " " + (s.text or "") for s in c.skills))
    out = set()
    for tag, needles in _TAG_RULES:
        if any(n in text for n in needles):
            out.add(tag)
    return frozenset(out)


@lru_cache(maxsize=None)
def _draw_amount(card_id: int) -> int:
    """Rough number of cards a draw trainer nets."""
    c = _card(card_id)
    if c is None:
        return 0
    text = _norm(" ".join(s.text or "" for s in c.skills))
    best = 0
    for n in (8, 7, 6, 5, 4, 3, 2, 1):
        if f"draw {n} " in text or f"draw {n} cards" in text or f"you have {n} cards" in text:
            best = max(best, n)
            break
    if "draw cards until" in text and best == 0:
        best = 5
    return best


# --------------------------------------------------------------- state helpers


def _me(state: State):
    return state.players[state.yourIndex]


def _opp(state: State):
    return state.players[1 - state.yourIndex]


def _active_of(player):
    if not player.active or player.active[0] is None:
        return None
    return player.active[0]


def _active_pokemon(state: State):
    return _active_of(_me(state))


def _opp_active(state: State):
    return _active_of(_opp(state))


def _opp_active_hp(state: State) -> int | None:
    p = _opp_active(state)
    return None if p is None else p.hp


def _hand_card(state: State, hand_index: int | None):
    if hand_index is None:
        return None
    me = _me(state)
    if me.hand is None or hand_index < 0 or hand_index >= len(me.hand):
        return None
    return me.hand[hand_index]


def _prizes_left(player) -> int:
    return len(player.prize) if player.prize is not None else 6


def _energy_count(pokemon) -> int:
    return len(pokemon.energies) if pokemon is not None else 0


def _has_tool_tag(pokemon, needle: str) -> bool:
    if pokemon is None or not pokemon.tools:
        return False
    for tc in pokemon.tools:
        c = _card(tc.id)
        if c is None:
            continue
        if needle in _norm(" ".join(s.text or "" for s in c.skills)):
            return True
    return False


def _weakness_multiplier(attacker, defender) -> tuple[float, int]:
    """Return (multiplier, flat_modifier) from Weakness / Resistance."""
    if attacker is None or defender is None:
        return (1.0, 0)
    ac = _card(attacker.id)
    dc = _card(defender.id)
    if ac is None or dc is None:
        return (1.0, 0)
    mult, flat = 1.0, 0
    if dc.weakness is not None and int(dc.weakness) == int(ac.energyType):
        mult = 2.0
    if dc.resistance is not None and int(dc.resistance) == int(ac.energyType):
        flat = -30
    return (mult, flat)


# -------------------------------------------------- conditional attack damage
#
# The deck's two win conditions print 0 damage and compute it from text. A
# printed-damage model rates them at 0 and never plays them (v6 measured 0/8 on
# Hammer-lanche and 0/6 on Riptide). Riders are parsed once per attack id and
# cached; evaluation then only touches the board.

_ENERGY_BRACE: dict[str, int] = {
    "g": int(EnergyType.GRASS),
    "r": int(EnergyType.FIRE),
    "w": int(EnergyType.WATER),
    "l": int(EnergyType.LIGHTNING),
    "p": int(EnergyType.PSYCHIC),
    "f": int(EnergyType.FIGHTING),
    "d": int(EnergyType.DARKNESS),
    "m": int(EnergyType.METAL),
    "y": int(EnergyType.COLORLESS),
}

# (kind, params...) — parsed once per attack, then evaluated against the board.
_RIDER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Hammer-lanche: mill top N, X damage per Basic {T} Energy milled.
    (
        "mill_energy",
        re.compile(
            r"discard the top (\d+) cards of your deck.*?"
            r"does (\d+) damage for each basic \{([a-z])\} energy"
        ),
    ),
    # Riptide: X damage per Basic {T} Energy already in the discard pile.
    (
        "discard_energy_typed",
        re.compile(
            r"does (\d+) damage for each basic \{([a-z])\} energy card in your discard pile"
        ),
    ),
    (
        "discard_energy_any",
        re.compile(r"does (\d+) damage for each basic energy card in your discard pile"),
    ),
    (
        "self_energy_typed",
        re.compile(
            r"discard (?:up to |all )?(\d+)? ?\{([a-z])\} energy from this pokemon"
            r".*?does (\d+) damage for each"
        ),
    ),
    (
        "self_energy_any",
        re.compile(r"discard all energy from this pokemon.*?does (\d+) damage for each"),
    ),
    ("coins", re.compile(r"flip (\d+) coins?\.\s*this attack does (\d+) damage for each heads")),
    ("bench_count", re.compile(r"does (\d+) damage for each of your benched pokemon")),
)

_STADIUM_RIDER = re.compile(r"if a stadium is in play, this attack does (\d+) more damage")
_BURN_RIDER = re.compile(
    r"if your opponent.?s active pokemon is burned, this attack does (\d+) more damage"
)


@lru_cache(maxsize=None)
def _attack_rider(attack_id: int | None) -> tuple:
    """Parse an attack's text rider once. Returns ('none',) when printed-only."""
    a = _attack(attack_id)
    if a is None:
        return ("none",)
    nt = _norm(a.text or "")
    if not nt:
        return ("none",)
    for kind, pat in _RIDER_PATTERNS:
        m = pat.search(nt)
        if not m:
            continue
        g = m.groups()
        if kind == "mill_energy":
            return (kind, int(g[0]), int(g[1]), _ENERGY_BRACE.get(g[2]))
        if kind in ("discard_energy_typed",):
            return (kind, int(g[0]), _ENERGY_BRACE.get(g[1]))
        if kind in ("discard_energy_any", "self_energy_any", "bench_count"):
            return (kind, int(g[0]))
        if kind == "self_energy_typed":
            n_max = int(g[0]) if g[0] else 99
            return (kind, n_max, _ENERGY_BRACE.get(g[1]), int(g[2]))
        if kind == "coins":
            return (kind, int(g[0]), int(g[1]))
    flat = 0
    m = _STADIUM_RIDER.search(nt)
    if m:
        flat = int(m.group(1))
        return ("stadium_bonus", flat)
    m = _BURN_RIDER.search(nt)
    if m:
        return ("burn_bonus", int(m.group(1)))
    return ("none",)


@lru_cache(maxsize=None)
def _attack_deals_unmodelled_damage(attack_id: int | None) -> bool:
    """Printed 0, text talks about damage, but no rider pattern matched."""
    a = _attack(attack_id)
    if a is None or (a.damage or 0) > 0 or not a.text:
        return False
    if _attack_rider(attack_id)[0] != "none":
        return False
    nt = _norm(a.text)
    return "damage" in nt and "less damage" not in nt


def _is_basic_energy(card_id: int, energy_type: int | None = None) -> bool:
    c = _card(card_id)
    if c is None or int(c.cardType) != 5:
        return False
    if energy_type is None:
        return True
    return int(c.energyType) == int(energy_type)


def _unseen_pool(state: State) -> Counter:
    """
    Our own deck + face-down prizes, i.e. our decklist minus everything we can
    already see. Memoised on the state object: mill estimates are queried once
    per candidate action and states are short-lived.
    """
    cached = getattr(state, "_cabt_unseen", None)
    if cached is not None:
        return cached
    if not _OUR_DECK:
        rem: Counter = Counter()
    else:
        rem = Counter(_OUR_DECK)
        for cid in _visible_card_ids(state, state.yourIndex):
            if rem[cid] > 0:
                rem[cid] -= 1
    try:
        setattr(state, "_cabt_unseen", rem)
    except Exception:
        pass
    return rem


def _count_energy_on(pokemon, energy_type: int | None = None) -> int:
    if pokemon is None:
        return 0
    if energy_type is None:
        return len(pokemon.energies)
    return sum(1 for e in pokemon.energies if int(e) == int(energy_type))


def _text_damage_estimate(
    attack_id: int | None, state: State, conservative: bool = False
) -> float:
    """
    Expected damage of an attack, printed value plus its text rider.

    `conservative=True` returns a low quantile instead of the mean. Mill damage
    is 100 x Binomial(6, energy density): the mean is right for ranking attacks
    over a race, but committing to a knockout on the mean is wrong three times
    out of four against a full-HP Mega.
    """
    a = _attack(attack_id)
    if a is None:
        return 0.0
    printed = float(a.damage or 0)
    if not _flag("CABT_V7_TEXTDMG"):
        return printed
    rider = _attack_rider(attack_id)
    kind = rider[0]

    if kind == "none":
        if printed <= 0 and _attack_deals_unmodelled_damage(attack_id):
            # 158 attacks in the pool print 0 and compute damage from text forms
            # this parser does not recognise. Scoring them 0 is what made the
            # agent refuse Hammer-lanche; do not repeat it for the opponent's
            # cards inside rollouts. A cost-scaled floor is deliberately low —
            # real 3-energy attacks do 200+.
            return 35.0 * max(1, _attack_cost(attack_id))
        return printed

    if kind == "mill_energy":
        n_top, per, et = rider[1], rider[2], rider[3]
        rem = _unseen_pool(state)
        total = sum(rem.values())
        if total <= 0:
            return printed
        matching = sum(n for cid, n in rem.items() if _is_basic_energy(cid, et))
        # Each unseen card is equally likely to be on top of the deck, so the
        # expected number of hits in the top n_top is n_top * matching / total.
        # Cap by how many cards we could actually mill.
        n_top = min(n_top, max(1, _me(state).deckCount))
        p = matching / total
        mean = float(per) * n_top * p
        if conservative and _flag("CABT_V7_LETHALQ"):
            sd = float(per) * math.sqrt(max(0.0, n_top * p * (1.0 - p)))
            mean = max(0.0, mean - 0.85 * sd)
        return printed + mean

    if kind == "discard_energy_typed":
        per, et = rider[1], rider[2]
        cnt = sum(1 for c in _me(state).discard if _is_basic_energy(c.id, et))
        return printed + float(per * cnt)

    if kind == "discard_energy_any":
        per = rider[1]
        cnt = sum(1 for c in _me(state).discard if _is_basic_energy(c.id))
        return printed + float(per * cnt)

    if kind == "self_energy_typed":
        n_max, et, per = rider[1], rider[2], rider[3]
        have = _count_energy_on(_active_pokemon(state), et)
        return printed + float(per * min(n_max, have))

    if kind == "self_energy_any":
        per = rider[1]
        return printed + float(per * _count_energy_on(_active_pokemon(state)))

    if kind == "coins":
        n, per = rider[1], rider[2]
        if conservative and _flag("CABT_V7_LETHALQ"):
            return printed + max(0.0, 0.5 * n * per - 0.85 * per * math.sqrt(0.25 * n))
        return printed + 0.5 * n * per

    if kind == "bench_count":
        return printed + float(rider[1] * len(_me(state).bench))

    if kind == "stadium_bonus":
        return printed + (float(rider[1]) if state.stadium else 0.0)

    if kind == "burn_bonus":
        return printed + (float(rider[1]) if _opp(state).burned else 0.0)

    return printed


def _effective_damage(
    attack_id: int | None, state: State, conservative: bool = False
) -> int:
    """
    Expected attack damage with Weakness / Resistance / damage tools.

    Unlike a printed-damage model this sees text riders, so greedy lethal checks
    and MAIN attack ranking value Hammer-lanche / Riptide correctly.
    `conservative=True` gives the low-quantile figure used to commit to a KO.
    """
    base = _text_damage_estimate(attack_id, state, conservative)
    if base <= 0:
        return int(base)
    me_active = _active_pokemon(state)
    opp_active = _opp_active(state)
    dmg = float(base)
    # Damage-boost tools (Maximum Belt style) only apply against Pokemon ex.
    if me_active is not None and opp_active is not None:
        oc = _card(opp_active.id)
        if oc is not None and (oc.ex or oc.megaEx) and _has_tool_tag(me_active, "50 more damage"):
            dmg += 50.0
    mult, flat = _weakness_multiplier(me_active, opp_active)
    dmg = dmg * mult + flat
    return int(max(0.0, dmg))


def _attack_self_mill(attack_id: int | None) -> int:
    """Cards this attack discards from our own deck (Hammer-lanche mills 6)."""
    rider = _attack_rider(attack_id)
    return rider[1] if rider[0] == "mill_energy" else 0


def _attack_is_variable(attack_id: int | None) -> bool:
    """True when the printed number is not the whole story."""
    if _attack_rider(attack_id)[0] != "none":
        return True
    a = _attack(attack_id)
    return bool(a is not None and a.text and "more damage" in _norm(a.text))


def _probe_attack_damage(
    obs: Observation,
    decklist: list[int],
    action: list[int],
    rng: random.Random,
    samples: int = 1,
) -> int | None:
    """
    Engine-truth damage for one ATTACK option, obtained by actually stepping it.

    Returns the largest observed HP loss on the defending Active, or _LETHAL if
    the step takes a prize / removes the defender. None when probing fails, so
    the caller keeps its text estimate.
    """
    state = obs.current
    if state is None or not obs.search_begin_input:
        return None
    root_player = state.yourIndex
    opp_i = 1 - root_player
    before = _active_of(state.players[opp_i])
    if before is None:
        return None
    hp0, serial0 = before.hp, before.serial
    prizes0 = _prizes_left(state.players[root_player])
    best = 0
    any_ok = False
    for _ in range(max(1, samples)):
        handle = None
        child = None
        try:
            yd, yp, od, op, oh, oa = _fill_hidden(obs, decklist, rng)
            handle = search_begin(
                obs,
                your_deck=yd,
                your_prize=yp,
                opponent_deck=od,
                opponent_prize=op,
                opponent_hand=oh,
                opponent_active=oa,
                manual_coin=False,
            )
            child = search_step(handle.searchId, action)
            after = child.observation.current
            if after is None:
                continue
            any_ok = True
            if _prizes_left(after.players[root_player]) < prizes0:
                return _LETHAL
            after_opp = _active_of(after.players[opp_i])
            if after_opp is None or after_opp.serial != serial0:
                return _LETHAL
            best = max(best, max(0, hp0 - after_opp.hp))
        except Exception:
            continue
        finally:
            for h in (child, handle):
                if h is not None:
                    try:
                        search_release(h.searchId)
                    except Exception:
                        pass
            try:
                search_end()
            except Exception:
                pass
    return best if any_ok else None


def _attack_damage_table(
    obs: Observation,
    decklist: list[int],
    rng: random.Random,
    deadline: float,
    probe: bool = True,
) -> dict[int, int]:
    """
    Per-option damage for the ATTACK options of a MAIN select.

    Contains an entry **only for options actually stepped through the engine**.
    Everything else is left out on purpose, so the caller falls back to the
    analytic estimator and keeps its mean / low-quantile distinction (a mean
    written into this table would silently become the lethal threshold).
    """
    out: dict[int, int] = {}
    select, state = obs.select, obs.current
    if select is None or state is None:
        return out
    if not probe or not _flag("CABT_V7_PROBE"):
        return out
    if not (select.type == SelectType.MAIN or select.context == SelectContext.MAIN):
        return out
    opp_hp = _opp_active_hp(state)
    attack_opts = [i for i, o in enumerate(select.option) if o.type == OptionType.ATTACK]
    for i in attack_opts:
        est = _effective_damage(select.option[i].attackId, state)
        near_lethal = opp_hp is not None and opp_hp < 900 and est + 100 >= opp_hp
        if not (_attack_is_variable(select.option[i].attackId) or near_lethal):
            continue
        if time.time() + _PROBE_MIN_SLACK_S >= deadline:
            break
        probed = _probe_attack_damage(obs, decklist, [i], rng, samples=1)
        if probed is not None:
            # One determinization is one sample of a stochastic mill; blend it
            # with the analytic expectation instead of trusting either alone.
            out[i] = probed if probed >= _LETHAL else int(round(0.5 * probed + 0.5 * est))
    return out


def _board_features(state: State) -> dict[str, float]:
    me, opp = _me(state), _opp(state)
    active = _active_pokemon(state)
    opp_hp = _opp_active_hp(state)
    energy_on_active = _energy_count(active)
    my_hp_frac = (active.hp / active.maxHp) if active and active.maxHp > 0 else 0.0
    need = 0
    if active is not None:
        need = max(0, _min_attack_cost(active.id) - energy_on_active)
        best_cost = _best_attack(active.id)[1]
        need = max(need, min(3, best_cost) - energy_on_active)
    return {
        "my_prizes": float(_prizes_left(me)),
        "opp_prizes": float(_prizes_left(opp)),
        "prize_lead": float(_prizes_left(opp) - _prizes_left(me)),
        "opp_hp": float(opp_hp if opp_hp is not None else 999),
        "energy_on_active": float(energy_on_active),
        "energy_need": float(max(0, need)),
        "my_hp_frac": my_hp_frac,
        "bench_count": float(len(me.bench)),
        "opp_bench_count": float(len(opp.bench)),
        "hand_count": float(len(me.hand or [])),
        "turn": float(state.turn),
    }


# --------------------------------------------------------------- small helpers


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
    if opt.cardId:
        return opt.cardId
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
    if area == AreaType.PRIZE and pl.prize and 0 <= idx < len(pl.prize) and pl.prize[idx]:
        return pl.prize[idx].id
    return None


# ------------------------------------------------------------ deck-aware state

# Filled once per episode from deck.csv; drives "is this our main attacker".
_DECK_ATTACKERS: dict[int, float] = {}
_DECK_ENERGY_IDS: list[int] = []
_DECK_TOP_ATTACKER: int | None = None
_DECK_BEST_RANK: float = 0.0


def _profile_deck(decklist: list[int]) -> None:
    """
    Rank every Pokemon in our decklist. A Basic that evolves into one of our
    strong Evolution cards inherits most of that card's value, so search and
    bench decisions treat 'Snover' as 'the thing that becomes Mega Abomasnow'
    without any card ids being hardcoded.
    """
    global _DECK_ATTACKERS, _DECK_ENERGY_IDS, _DECK_TOP_ATTACKER, _DECK_BEST_RANK
    global _OUR_ENERGY_ID
    _OUR_ENERGY_ID = None  # decklist changed; recompute the padding energy
    base: dict[int, float] = {}
    energies: list[int] = []
    for cid in set(decklist):
        c = _card(cid)
        if c is None:
            continue
        if int(c.cardType) == 0:
            base[cid] = _attacker_quality(cid)
        elif int(c.cardType) in (5, 6):
            energies.append(cid)

    # name -> best rank of an evolution in our deck that evolves from that name
    evolves_into: dict[str, float] = {}
    for cid, q in base.items():
        c = _card(cid)
        if c is not None and c.evolvesFrom:
            prev = evolves_into.get(c.evolvesFrom, 0.0)
            if q > prev:
                evolves_into[c.evolvesFrom] = q

    ranked = dict(base)
    # Two passes so Basic -> Stage1 -> Stage2 chains propagate downward.
    for _ in range(2):
        for cid in list(ranked):
            c = _card(cid)
            if c is None or not c.name:
                continue
            nxt = evolves_into.get(c.name)
            if nxt is not None:
                inherited = nxt * 0.80
                if inherited > ranked[cid]:
                    ranked[cid] = inherited
                    evolves_into[c.evolvesFrom] = max(
                        evolves_into.get(c.evolvesFrom, 0.0), inherited
                    ) if c.evolvesFrom else evolves_into.get(c.evolvesFrom, 0.0)

    _DECK_ATTACKERS = ranked
    _DECK_ENERGY_IDS = energies
    _DECK_TOP_ATTACKER = max(ranked, key=ranked.get) if ranked else None
    _DECK_BEST_RANK = max(ranked.values()) if ranked else 0.0


def _deck_rank(card_id: int | None) -> float:
    if card_id is None:
        return 0.0
    return _DECK_ATTACKERS.get(card_id, _attacker_quality(card_id))


def _holds_key_piece(state: State) -> bool:
    """True if our hand already contains a top-tier attacker (or its Basic)."""
    if _DECK_BEST_RANK <= 0.0:
        return False
    threshold = _DECK_BEST_RANK * 0.75
    return any(_deck_rank(h) >= threshold for h in _hand_ids(state))


# ------------------------------------------------------------- select handlers


def _score_pokemon_card_option(opt: Option, select: SelectData, state: State) -> float:
    cid = _resolve_option_card_id(opt, select, state)
    if cid is None:
        return 0.0
    data = _card(cid)
    if data is None:
        return 0.0
    if int(data.cardType) != 0:
        return 5.0
    return _deck_rank(cid)


def _score_setup_active(opt: Option, state: State | None) -> float:
    if state is None:
        return 0.0
    me = _me(state)
    cid = None
    if me.hand and opt.index is not None and 0 <= opt.index < len(me.hand):
        cid = me.hand[opt.index].id
    if cid is None:
        return 0.0
    card = _card(cid)
    if card is None:
        return 0.0
    score = _deck_rank(cid)
    # Prefer starting with something that can attack early and is cheap to fuel.
    score -= _min_attack_cost(cid) * 8.0
    # Avoid opening with a 3-prize liability if a cheaper body exists.
    score -= (_prize_value(cid) - 1) * 15.0
    if me.hand:
        hand_ids = [c.id for c in me.hand]
        # Basic that we can evolve into something big right now.
        for hid in hand_ids:
            hc = _card(hid)
            if hc is not None and hc.evolvesFrom and card.name and hc.evolvesFrom == card.name:
                score += 55.0
                break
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
    if select.minCount == 0:
        # A wide setup bench is worth far more than the extra prize exposure:
        # it prevents "no Pokemon left" losses and enables switching.
        #
        # With 6 Basics in 60 cards, 74% of post-mulligan opening hands hold
        # exactly one Basic, and ~30% of games end by turn 3 with all prizes
        # still on the table — i.e. somebody ran out of Pokemon. A Basic held in
        # hand can always be benched later at no cost, so holding one back only
        # ever loses games. Bench every Basic we are offered.
        take_n = select.maxCount if _flag("CABT_V7_BENCHALL") else min(select.maxCount, 3)
        return [i for i, _ in scored[:take_n]]

    chosen = [i for i, _ in scored[: select.maxCount]]
    return _fill_to_min(chosen, idxs, select, rng)


def choose_yes_no(select: SelectData, state: State | None, rng: random.Random) -> list[int]:
    opts = select.option
    yes_idx = next((i for i, o in enumerate(opts) if o.type == OptionType.YES), None)
    no_idx = next((i for i, o in enumerate(opts) if o.type == OptionType.NO), None)
    ctx = select.context

    prefer_yes = True
    if ctx == SelectContext.IS_FIRST:
        prefer_yes = _GO_FIRST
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


# ------------------------------------------------------------- MAIN evaluation


def _in_play_ids(state: State) -> set[int]:
    me = _me(state)
    ids: set[int] = set()
    a = _active_pokemon(state)
    if a is not None:
        ids.add(a.id)
    for p in me.bench:
        ids.add(p.id)
    return ids


def _hand_ids(state: State) -> list[int]:
    me = _me(state)
    return [c.id for c in (me.hand or [])]


def _play_card_score(cid: int | None, state: State, feat: dict[str, float]) -> float:
    data = _card(cid) if cid is not None else None
    if data is None:
        return 5.0
    ct = int(data.cardType)
    tags = _tags(cid)

    if ct == 0:  # Pokemon
        in_play = _in_play_ids(state)
        n_in_play = 1 + int(feat["bench_count"])
        score = 55.0 + _deck_rank(cid) * 0.25
        if feat["bench_count"] >= 4:
            score -= 55.0
        elif n_in_play <= 2:
            score += 55.0  # a thin board loses to a single knockout
        if cid in in_play:
            score -= 10.0
        # Basics that unlock an evolution already in hand are worth more.
        for hid in _hand_ids(state):
            hc = _card(hid)
            if hc is not None and hc.evolvesFrom and hc.evolvesFrom == data.name:
                score += 35.0
                break
        return score

    if ct == 3:  # Supporter
        if state.supporterPlayed:
            return 1.0
        score = 70.0
        n = _draw_amount(cid)
        if "draw" in tags and n:
            hand_n = feat["hand_count"]
            # Shuffle-draw effects are best on a thin hand.
            score = 60.0 + n * 12.0 - max(0.0, hand_n - 3.0) * 9.0
        if "search_pokemon" in tags:
            # Highest when we do not yet hold the deck's key attacker.
            score = max(score, 70.0 if _holds_key_piece(state) else 155.0)
            if feat["bench_count"] <= 1:
                score += 25.0
        if "search_trainer" in tags:
            score = max(score, 95.0)
        if "energy_accel" in tags or "energy_search" in tags:
            score = max(score, 145.0 if feat["energy_need"] > 0 else 55.0)
        if "gust" in tags:
            opp = _opp(state)
            if opp.bench:
                score = max(score, 155.0 if feat["energy_on_active"] >= 2 else 95.0)
            else:
                score = 15.0
        if "heal" in tags:
            score = max(score, 110.0 if feat["my_hp_frac"] < 0.45 else 25.0)
        return score

    if ct == 1:  # Item
        score = 60.0
        if "search_pokemon" in tags:
            score = 55.0 if _holds_key_piece(state) else 150.0
        if "energy_accel" in tags or "energy_search" in tags:
            score = max(score, 120.0 if feat["energy_need"] > 0 else 45.0)
        if "recover" in tags:
            score = max(score, 85.0)
        if "gust" in tags:
            score = max(score, 150.0 if _opp(state).bench else 15.0)
        if "switch_self" in tags:
            score = max(score, 100.0 if feat["my_hp_frac"] < 0.4 else 25.0)
        if "draw" in tags:
            score = max(score, 55.0 + _draw_amount(cid) * 8.0)
        return score

    if ct == 2:  # Tool
        active = _active_pokemon(state)
        if active is not None and active.tools:
            return 5.0
        return 110.0 if feat["energy_on_active"] >= 1 else 80.0

    if ct == 4:  # Stadium
        return 50.0 if not state.stadiumPlayed else 3.0

    if ct in (5, 6):
        return 45.0
    return 20.0


def _attach_score(opt: Option, state: State, feat: dict[str, float]) -> float:
    me = _me(state)
    if opt.inPlayArea == AreaType.ACTIVE:
        active = _active_pokemon(state)
        if active is None:
            return 150.0
        if feat["energy_need"] > 0:
            return 240.0
        # Active is already fuelled: prefer building a bench attacker instead.
        return 90.0
    idx = opt.inPlayIndex or 0
    if idx < len(me.bench):
        p = me.bench[idx]
        need = max(0, min(3, _best_attack(p.id)[1]) - _energy_count(p))
        if need <= 0:
            return 40.0
        return 120.0 + _deck_rank(p.id) * 0.08
    return 60.0


def _evolve_score(opt: Option, state: State, feat: dict[str, float]) -> float:
    hc = _hand_card(state, opt.index) if opt.area == AreaType.HAND else None
    new_id = hc.id if hc else None
    base = 170.0 if opt.inPlayArea == AreaType.ACTIVE else 135.0
    if new_id is None:
        return base
    gain = _deck_rank(new_id)
    old = None
    me = _me(state)
    if opt.inPlayArea == AreaType.ACTIVE:
        old = _active_pokemon(state)
    elif opt.inPlayIndex is not None and opt.inPlayIndex < len(me.bench):
        old = me.bench[opt.inPlayIndex]
    if old is not None:
        gain -= _deck_rank(old.id)
    return base + max(0.0, gain) * 0.35


def _score_main_option(
    i: int,
    opt: Option,
    state: State,
    feat: dict[str, float],
    damage_override: dict[int, int] | None = None,
) -> float:
    """Joint MAIN-phase score -- higher wins. END is intentionally low."""
    t = opt.type

    if t == OptionType.ATTACH:
        return _attach_score(opt, state, feat)

    if t == OptionType.EVOLVE:
        return _evolve_score(opt, state, feat)

    if t == OptionType.PLAY:
        hc = _hand_card(state, opt.index)
        return _play_card_score(hc.id if hc else None, state, feat)

    if t == OptionType.ABILITY:
        return 100.0

    if t == OptionType.ATTACK:
        if damage_override is not None and i in damage_override:
            effective = damage_override[i]
            safe = effective
        else:
            effective = _effective_damage(opt.attackId, state)
            safe = _effective_damage(opt.attackId, state, conservative=True)
        opp_hp = feat["opp_hp"]
        lethal = opp_hp < 900 and safe >= opp_hp
        if lethal:
            opp_active = _opp_active(state)
            prize = _prize_value(opp_active.id) if opp_active is not None else 1
            score = 420.0 + min(effective, 600) + prize * 45.0
            if feat["my_prizes"] <= prize:
                score += 150.0  # this knockout closes the game
            return score
        if effective <= 0:
            return 110.0
        return 175.0 + effective

    if t == OptionType.RETREAT:
        if state.retreated:
            return -50.0
        active = _active_pokemon(state)
        me = _me(state)
        if active is None or not me.bench:
            return 10.0
        if feat["my_hp_frac"] < 0.3:
            # Only worth it if a benched Pokemon can actually attack.
            ready = any(_energy_count(p) >= _min_attack_cost(p.id) for p in me.bench)
            return 165.0 if ready else 60.0
        return 20.0

    if t == OptionType.DISCARD:
        return 15.0

    if t == OptionType.END:
        return 1.0 + min(feat["turn"], 20.0) * 0.1

    return 10.0


def choose_main(
    select: SelectData,
    state: State,
    rng: random.Random,
    damage_override: dict[int, int] | None = None,
) -> list[int]:
    """
    Priority cascade (search may still override):
      1) lethal ATTACK  2) ATTACH where needed  3) EVOLVE  4) strong PLAY
      5) ABILITY  6) best ATTACK  7) RETREAT when critical  8) END

    `damage_override` carries engine-probed ATTACK damage from the root, so the
    lethal check agrees with what search_step actually does.
    """
    opts = select.option
    if not opts:
        return []
    feat = _board_features(state)
    opp_hp = feat["opp_hp"]

    def atk_dmg(i: int) -> int:
        if damage_override is not None and i in damage_override:
            return damage_override[i]
        return _effective_damage(opts[i].attackId, state)

    def atk_lethal_dmg(i: int) -> int:
        """Low-quantile damage: what we are willing to bet a knockout on."""
        if damage_override is not None and i in damage_override:
            return damage_override[i]
        return _effective_damage(opts[i].attackId, state, conservative=True)

    attach_idxs = _indices_of(opts, OptionType.ATTACH)

    def best_attach() -> tuple[int, float] | None:
        if not attach_idxs:
            return None
        scored = [(i, _attach_score(opts[i], state, feat)) for i in attach_idxs]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[0]

    attack_idxs = _indices_of(opts, OptionType.ATTACK)
    if attack_idxs and _flag("CABT_EVAL_LETHAL", False):
        # Optional lethal gate; default policy ranks lethal against board value.
        # This keeps lethal as a feature experiment rather than a mandatory rule.
        # costs us least: a mill attack that is not needed for the KO just
        # burns 6 cards off our own deck for nothing.
        lethal_ranked = [
            (
                -_attack_self_mill(opts[i].attackId),
                min(atk_dmg(i), 600),
                i,
            )
            for i in attack_idxs
            if opp_hp < 900 and atk_lethal_dmg(i) >= opp_hp
        ]
        best_lethal = max(lethal_ranked)[2] if lethal_ranked else None
        if best_lethal is not None:
            # Attacking ends the turn, so bank this turn's free manual Energy
            # attachment first -- the knockout is still there afterwards.
            ba = best_attach()
            if (
                ba is not None
                and ba[1] >= 100.0
                and not state.energyAttached
                and _flag("CABT_V7_ATTACHFIRST")
            ):
                return [ba[0]]
            return [best_lethal]

    ba = best_attach()
    if ba is not None and ba[1] >= 100.0:
        return [ba[0]]

    evolve_idxs = _indices_of(opts, OptionType.EVOLVE)
    if evolve_idxs:
        evolve_idxs.sort(key=lambda i: _evolve_score(opts[i], state, feat), reverse=True)
        return [evolve_idxs[0]]

    play_idxs = _indices_of(opts, OptionType.PLAY)
    if play_idxs:
        scored_plays = [
            (i, _score_main_option(i, opts[i], state, feat, damage_override))
            for i in play_idxs
        ]
        scored_plays.sort(key=lambda x: x[1], reverse=True)
        best_play, best_play_score = scored_plays[0]
        if best_play_score >= 100.0 or not attack_idxs:
            return [best_play]

    ability_idxs = _indices_of(opts, OptionType.ABILITY)
    if ability_idxs:
        return [ability_idxs[0]]

    if ba is not None and ba[1] >= 60.0:
        return [ba[0]]

    if attack_idxs:
        attack_idxs.sort(key=atk_dmg, reverse=True)
        return [attack_idxs[0]]

    retreat_idxs = _indices_of(opts, OptionType.RETREAT)
    if retreat_idxs and not state.retreated:
        if _score_main_option(
            retreat_idxs[0], opts[retreat_idxs[0]], state, feat, damage_override
        ) >= 120.0:
            return [retreat_idxs[0]]

    end_idxs = _indices_of(opts, OptionType.END)
    if end_idxs:
        return [end_idxs[0]]

    scored = [
        (i, _score_main_option(i, opts[i], state, feat, damage_override))
        for i in range(len(opts))
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [scored[0][0]]


# ------------------------------------------------------------ leaf evaluation


def _side_score(player, is_root: bool) -> float:
    """Board strength of one side, from that side's own point of view."""
    score = 0.0
    active = _active_of(player)
    if active is not None:
        dealt = max(0, active.maxHp - active.hp)
        score -= dealt * 0.30
        score += _energy_count(active) * 18.0
        score += min(active.hp, 400) * 0.20
        # A damaged 3-prize Pokemon in the Active Spot is a liability.
        if active.maxHp > 0:
            frac = dealt / active.maxHp
            score -= frac * (_prize_value(active.id) - 1) * 85.0
    else:
        score -= 60.0
    for p in player.bench:
        score += 20.0
        score += _energy_count(p) * 8.0
        score -= max(0, p.maxHp - p.hp) * 0.10
    score += len(player.hand or []) * 3.0 if player.hand is not None else player.handCount * 3.0
    # Deck-out is a real loss condition here: Hammer-lanche mills 6 of our own
    # cards every time we attack, on top of the turn-start draw. A cliff at 2
    # cards is too late to steer away from it. Measured: grading from 12 cards
    # made the agent shy away from its own best attack and cost ~5 pp against
    # `first`, so the rail only bites where deck-out is genuinely imminent.
    if player.deckCount <= 6 and _flag("CABT_V7_DECKOUT"):
        score -= (7 - player.deckCount) ** 2 * 2.5
    if player.deckCount <= 2:
        score -= (3 - player.deckCount) * 90.0
    if player.paralyzed or player.asleep:
        score -= 35.0
    if player.confused:
        score -= 18.0
    return score


def evaluate_state(state: State | None, root_player: int | None = None) -> float:
    """Leaf evaluation (higher = better for root_player)."""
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
    # Prizes taken dominate everything else, and the last prizes matter most.
    score += (6.0 - my_prizes) * 145.0
    score -= (6.0 - opp_prizes) * 145.0
    if my_prizes <= 1:
        score += 90.0
    if opp_prizes <= 1:
        score -= 90.0

    score += _side_score(me, True)
    score -= _side_score(opp, False)

    if state.yourIndex == perspective:
        score += 12.0
    return score


# ----------------------------------------------------------- generic card pick


def choose_cardish(select: SelectData, state: State, rng: random.Random) -> list[int]:
    opts = select.option
    idxs = list(range(len(opts)))
    if not idxs:
        return []

    ctx = select.context
    st = select.type

    if st == SelectType.ATTACK or ctx in (SelectContext.ATTACK, SelectContext.DISABLE_ATTACK):
        scored = [(i, _effective_damage(opts[i].attackId, state)) for i in idxs]
        scored.sort(key=lambda x: x[1], reverse=True)
        return _fill_to_min([scored[0][0]], idxs, select, rng)

    if ctx in (SelectContext.DAMAGE, SelectContext.DAMAGE_COUNTER, SelectContext.DAMAGE_COUNTER_ANY):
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
        # Bring in the attacker that is closest to being able to attack.
        scored = []
        me = _me(state)
        for i in idxs:
            o = opts[i]
            cid = _resolve_option_card_id(o, select, state)
            s = _deck_rank(cid)
            if o.area == AreaType.BENCH and o.index is not None and o.index < len(me.bench):
                p = me.bench[o.index]
                need = max(0, _min_attack_cost(p.id) - _energy_count(p))
                s += 120.0 if need == 0 else -25.0 * need
                s += p.hp * 0.15
            scored.append((i, s))
        scored.sort(key=lambda x: x[1], reverse=True)
        return _fill_to_min([scored[0][0]], idxs, select, rng)

    if ctx in (
        SelectContext.TO_HAND,
        SelectContext.LOOK,
        SelectContext.EVOLVES_TO,
        SelectContext.TO_FIELD,
        SelectContext.TO_BENCH,
    ):
        scored = []
        me = _me(state)
        n_in_play = len(me.bench) + (1 if _active_pokemon(state) is not None else 0)
        for i in idxs:
            cid = _resolve_option_card_id(opts[i], select, state)
            c = _card(cid) if cid is not None else None
            if c is None:
                scored.append((i, 0.0))
                continue
            ct = int(c.cardType)
            if ct == 0:
                s = 100.0 + _deck_rank(cid) * 0.5
                if c.basic and n_in_play <= 2:
                    s += 60.0
            elif ct in (5, 6):
                s = 90.0
            elif ct == 3:
                s = 85.0 + _draw_amount(cid) * 5.0
            else:
                s = 70.0
            scored.append((i, s))
        scored.sort(key=lambda x: x[1], reverse=True)
        if select.minCount == 0 and select.maxCount > 0:
            good = [i for i, s in scored if s > 0]
            return good[: min(select.maxCount, max(1, len(good)))]
        k = _clamp_count(select, select.maxCount)
        return _fill_to_min([i for i, _ in scored[:k]], idxs, select, rng)

    if ctx in (
        SelectContext.DISCARD,
        SelectContext.DISCARD_ENERGY_CARD,
        SelectContext.DISCARD_TOOL_CARD,
        SelectContext.DISCARD_CARD_OR_ATTACHED_CARD,
        SelectContext.DISCARD_ENERGY,
        SelectContext.TO_DECK,
        SelectContext.TO_DECK_BOTTOM,
    ):
        if select.minCount == 0 and select.maxCount > 0:
            return []
        # Give up the least useful cards first.
        scored = []
        for i in idxs:
            cid = _resolve_option_card_id(opts[i], select, state)
            c = _card(cid) if cid is not None else None
            if c is None:
                scored.append((i, 50.0))
                continue
            ct = int(c.cardType)
            if ct == 0:
                keep = _deck_rank(cid) * 0.5 + 40.0
            elif ct in (5, 6):
                keep = 70.0
            elif ct == 3:
                keep = 60.0 + _draw_amount(cid) * 4.0
            else:
                keep = 55.0
            scored.append((i, keep))
        scored.sort(key=lambda x: x[1])  # lowest keep-value discarded first
        k = max(select.minCount, 1)
        return _fill_to_min([i for i, _ in scored[:k]], idxs, select, rng)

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
    if select.minCount == 0 and select.maxCount > 0:
        good = [i for i, s in scored if s > 0]
        return good[:1]
    k = _clamp_count(select, select.maxCount)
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


def choose_action(
    select: SelectData,
    state: State | None,
    rng: random.Random,
    damage_override: dict[int, int] | None = None,
) -> list[int]:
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
        return choose_main(select, state, rng, damage_override)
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


# ------------------------------------------------------- determinization / fill


_rng = random.Random()
_OUR_DECK: list[int] | None = None
_OUR_ENERGY_ID: int | None = None
_GO_FIRST = True


def _visible_card_ids(state: State, player_index: int | None = None) -> list[int]:
    ids: list[int] = []
    players = state.players if player_index is None else [state.players[player_index]]
    for pl in players:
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
    if player_index is None:
        if state.stadium:
            ids.extend(c.id for c in state.stadium)
        if state.looking:
            ids.extend(c.id for c in state.looking if c is not None)
    return ids


@lru_cache(maxsize=1)
def _fallback_basic_id() -> int:
    for c in all_card_data():
        if c.basic and int(c.cardType) == 0 and c.hp >= 60 and not c.ex and not c.megaEx:
            return c.cardId
    return 721


@lru_cache(maxsize=1)
def _fallback_energy_id() -> int:
    for c in all_card_data():
        if int(c.cardType) == 5:
            return c.cardId
    return 3


def _our_energy_id() -> int:
    """
    The Basic Energy our own deck actually runs.

    Padding a determinization with `_fallback_energy_id()` (card 1, Basic {G})
    is not neutral: it replaces Water Energy in the modelled deck, which halves
    the expected damage of any "X per Basic {W} Energy" attack and made the
    search veto Hammer-lanche. Always pad with the energy the deck plays.

    Cached: this runs inside `_fill_hidden`, i.e. once per simulation.
    """
    global _OUR_ENERGY_ID
    if _OUR_ENERGY_ID is not None:
        return _OUR_ENERGY_ID
    out = _fallback_energy_id()
    if _OUR_DECK:
        counts = Counter(cid for cid in _OUR_DECK if _is_basic_energy(cid))
        if counts:
            out = counts.most_common(1)[0][0]
    _OUR_ENERGY_ID = out
    return out


def _dominant_energy(card_ids: Iterable[int]) -> int | None:
    counts = Counter(cid for cid in card_ids if _is_basic_energy(cid))
    return counts.most_common(1)[0][0] if counts else None


def _opponent_prior(state: State, seen: Counter | None = None) -> list[int]:
    """
    Build a plausible 60-card opponent list from what we have actually seen of
    their board, topped up with generic basics / energy. Far better than
    assuming the opponent mirrors our decklist.

    `seen` lets the caller reuse a Counter it already built — this runs once per
    simulation and scanning the board twice halves the achievable sim count.
    """
    if seen is None:
        seen = Counter(_visible_card_ids(state, 1 - state.yourIndex))
    pool: list[int] = []
    for cid, n in seen.items():
        c = _card(cid)
        if c is None:
            continue
        cap = 60 if int(c.cardType) == 5 else 4
        pool.extend([cid] * min(cap, max(n, n + 1)))
    basic = _fallback_basic_id()
    # Fill with the energy they have actually shown; guessing Grass against a
    # Water deck makes every determinized opponent turn wrong.
    energy = _dominant_energy(seen.elements()) or _our_energy_id()
    # Guess a conventional ratio for the unseen remainder.
    i = 0
    while len(pool) < 60:
        pool.append(energy if (i % 3) else basic)
        i += 1
    return pool[:60]


def _fill_hidden(
    obs: Observation,
    decklist: list[int],
    rng: random.Random,
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int]]:
    """Stochastic hidden-info fill consistent with zone counts."""
    state = obs.current
    assert state is not None
    me = _me(state)
    opp = _opp(state)

    # --- our own hidden zones come from our real decklist minus what we can see
    rem = Counter(decklist)
    for cid in _visible_card_ids(state, state.yourIndex):
        if rem[cid] > 0:
            rem[cid] -= 1
    my_pool: list[int] = []
    for cid, n in rem.items():
        my_pool.extend([cid] * n)
    fill_fix = _flag("CABT_V7_FILL")
    energy = _our_energy_id() if fill_fix else _fallback_energy_id()
    # Only ever pad if the pool is genuinely short of the zones it has to fill,
    # and pad with our own energy. v6 padded unconditionally to 80 cards with
    # Basic {G} Energy, which cut the modelled Water density of our own deck
    # from ~56% to ~36% -- enough for the search to reject Hammer-lanche.
    my_need = me.deckCount + (len(me.prize) if me.prize else 0) if fill_fix else 80
    while len(my_pool) < my_need:
        my_pool.append(energy)
    rng.shuffle(my_pool)

    # --- opponent hidden zones come from an observation-driven prior
    opp_seen = Counter(_visible_card_ids(state, 1 - state.yourIndex))
    opp_pool = _opponent_prior(state, opp_seen)
    opp_rem = Counter(opp_pool)
    for cid, n in opp_seen.items():
        take = min(n, opp_rem[cid])
        opp_rem[cid] -= take
    opp_list: list[int] = []
    for cid, n in opp_rem.items():
        opp_list.extend([cid] * n)
    basic = _fallback_basic_id()
    if fill_fix:
        opp_energy = _dominant_energy(opp_seen.elements()) or _our_energy_id()
    else:
        opp_energy = energy
    opp_need = (
        opp.deckCount + (len(opp.prize) if opp.prize else 0) + opp.handCount + 2
        if fill_fix
        else 80
    )
    while len(opp_list) < opp_need:
        opp_list.append(opp_energy if len(opp_list) % 3 else basic)
    rng.shuffle(opp_list)

    def take(pool: list[int], n: int, prefer_basic: bool = False) -> list[int]:
        out: list[int] = []
        if n <= 0:
            return out
        if prefer_basic:
            for i, cid in enumerate(pool):
                c = _card(cid)
                if c is not None and c.basic and int(c.cardType) == 0:
                    out.append(pool.pop(i))
                    break
            if not out:
                out.append(basic)
        while len(out) < n:
            out.append(pool.pop() if pool else energy)
        return out

    your_prize: list[int] = []
    if me.prize:
        for c in me.prize:
            your_prize.append(c.id if c is not None else take(my_pool, 1)[0])
    your_deck = take(my_pool, me.deckCount)

    opp_prize: list[int] = []
    if opp.prize:
        for c in opp.prize:
            opp_prize.append(c.id if c is not None else take(opp_list, 1)[0])

    opp_deck = take(opp_list, opp.deckCount, prefer_basic=(state.turn <= 0))
    if state.turn <= 0 and not any(
        (_card(c) is not None and _card(c).basic and int(_card(c).cardType) == 0) for c in opp_deck
    ):
        if opp_deck:
            opp_deck[0] = basic
        else:
            opp_deck = [basic]

    opp_hand = take(opp_list, opp.handCount)
    if state.turn <= 0 and opp.handCount > 0:
        if not any(
            (_card(c) is not None and _card(c).basic and int(_card(c).cardType) == 0)
            for c in opp_hand + opp_deck
        ):
            opp_hand[0] = basic

    opp_active: list[int] = []
    if opp.active and len(opp.active) > 0 and opp.active[0] is None:
        opp_active = [basic]

    return your_deck, your_prize, opp_deck, opp_prize, opp_hand, opp_active


# ------------------------------------------------------------------- search


def _candidate_actions(
    select: SelectData,
    state: State | None,
    rng: random.Random,
    damage_override: dict[int, int] | None = None,
) -> list[list[int]]:
    opts = select.option
    if not opts:
        return [[]]

    primary = choose_action(select, state, rng, damage_override)
    cands: list[list[int]] = [primary]

    if (select.type == SelectType.MAIN or select.context == SelectContext.MAIN) and state is not None:
        feat = _board_features(state)
        scored = [
            (i, _score_main_option(i, opts[i], state, feat, damage_override))
            for i in range(len(opts))
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        for i, _ in scored[:_SEARCH_BRANCH]:
            a = [i]
            if a not in cands:
                cands.append(a)
        # Attacks decide the game and their scores are estimates; never let the
        # branch cap silently drop one.
        for i in _indices_of(opts, OptionType.ATTACK):
            a = [i]
            if a not in cands:
                cands.append(a)
        return cands[: _SEARCH_BRANCH + 4]
    else:
        if select.maxCount == 1 and select.minCount <= 1:
            for i in range(min(len(opts), _SEARCH_BRANCH)):
                a = [i]
                if a not in cands:
                    cands.append(a)

    return cands[: _SEARCH_BRANCH + 1]


def _plan_value(search_state, rng: random.Random, deadline: float, depth_left: int, root_player: int) -> float:
    obs = search_state.observation
    cur = obs.current
    if cur is not None and cur.result >= 0:
        return evaluate_state(cur, root_player)
    if depth_left <= 0 or time.time() > deadline:
        return evaluate_state(cur, root_player)
    if obs.select is None or not obs.select.option:
        return evaluate_state(cur, root_player)

    action = choose_action(obs.select, cur, rng)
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
                scores[key].append(_plan_value(child, rng, deadline, _SEARCH_DEPTH - 1, root_player))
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


def _expectimax_choose(
    obs: Observation,
    decklist: list[int],
    rng: random.Random,
    budget_s: float,
    damage_override: dict[int, int] | None = None,
) -> list[int] | None:
    """v3 expectimax policy — reliable fallback when ISMCTS is shallow/fails."""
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
    heur = choose_action(select, state, rng, damage_override)
    deadline = time.time() + budget_s
    cands = _candidate_actions(select, state, rng, damage_override)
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
            s = sum(vals) / len(vals)
            if key == tuple(heur):
                s += 0.5
            if s > det_best_score:
                det_best_score, det_best_key = s, key
        if det_best_key is not None:
            votes[det_best_key] += 1
        dets_done += 1
        if time.time() + 0.05 >= deadline:
            break

    if not any(agg.values()):
        return None

    def avg(key: tuple[int, ...]) -> float:
        vals = agg.get(key) or []
        return sum(vals) / len(vals) if vals else -1e18

    total_votes = sum(votes.values()) or 1
    heur_key = tuple(heur)
    heur_score = avg(heur_key) + 12.0 * (votes.get(heur_key, 0) / total_votes)
    best_action, best_score = heur, heur_score + 1.0
    for action in cands:
        key = tuple(action)
        if not agg.get(key):
            continue
        score = avg(key) + 12.0 * (votes.get(key, 0) / total_votes)
        if action == heur:
            score += 1.0
        if score > best_score:
            best_score, best_action = score, action

    margin = _SEARCH_OVERRIDE_MARGIN
    if best_action != heur and votes.get(tuple(best_action), 0) >= max(3, (dets_done + 1) // 2 + 1):
        margin = max(10.0, margin - 6.0)
    if best_action != heur and best_score < heur_score + margin:
        return heur
    return best_action


# ------------------------------------------------------------------- ISMCTS


class _ISNode:
    __slots__ = ("N", "W", "children", "untried", "priors", "expanded")

    def __init__(self) -> None:
        self.N = 0
        self.W = 0.0
        self.children: dict[tuple[int, ...], _ISNode] = {}
        self.untried: list[tuple[int, ...]] = []
        self.priors: dict[tuple[int, ...], float] = {}
        self.expanded = False


def _rollout_plies() -> int:
    raw = os.environ.get(_ISMCTS_ROLLOUT_ENV)
    if raw is None or raw.strip() == "":
        return _ISMCTS_ROLLOUT_PLIES
    try:
        return max(0, int(raw))
    except ValueError:
        return _ISMCTS_ROLLOUT_PLIES


def _squash_value(raw: float) -> float:
    """Map evaluate_state (~±1e6 terminal, ~hundreds midgame) to [-1, 1].

    Scale 800 (was 400 in v4) preserves separation across 2–4 prize swings.
    """
    if raw >= 1e5:
        return 1.0
    if raw <= -1e5:
        return -1.0
    return math.tanh(raw / 800.0)


def _action_prior(
    select: SelectData,
    state: State | None,
    action: list[int],
    rng: random.Random,
    damage_override: dict[int, int] | None = None,
) -> float:
    """Heuristic prior in (0, 1] for PUCT bias."""
    if state is None or not action:
        return 0.05
    opts = select.option
    if select.type == SelectType.MAIN or select.context == SelectContext.MAIN:
        feat = _board_features(state)
        i = action[0]
        if 0 <= i < len(opts):
            raw = _score_main_option(i, opts[i], state, feat, damage_override)
            return 0.05 + 0.95 / (1.0 + math.exp(-raw / 40.0))
    # Prefer the heuristic choice; otherwise mild rank by index.
    heur = choose_action(select, state, rng)
    if action == heur:
        return 1.0
    return max(0.05, 0.6 - 0.05 * action[0])


def _root_actions(
    select: SelectData,
    state: State | None,
    rng: random.Random,
    heur: list[int],
    damage_override: dict[int, int] | None = None,
) -> list[list[int]]:
    """Candidate root actions ranked by heuristic prior (branch-capped)."""
    opts = select.option
    if not opts:
        return [heur]
    cands: list[list[int]] = []
    if select.maxCount == 1 and select.minCount <= 1:
        scored: list[tuple[float, list[int]]] = []
        for i in range(len(opts)):
            a = [i]
            scored.append((_action_prior(select, state, a, rng, damage_override), a))
        scored.sort(key=lambda x: x[0], reverse=True)
        for _, a in scored[:_ISMCTS_BRANCH]:
            cands.append(a)
        # Attacks are the decisive actions and their priors are estimates —
        # keep every one of them reachable from the root regardless of rank.
        for i in _indices_of(opts, OptionType.ATTACK):
            if [i] not in cands:
                cands.append([i])
    else:
        cands = _candidate_actions(select, state, rng, damage_override)
    if heur not in cands:
        cands = [heur] + cands
    # Dedup preserving order
    out: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for a in cands:
        k = tuple(a)
        if k not in seen:
            seen.add(k)
            out.append(a)
    n_attacks = len(_indices_of(opts, OptionType.ATTACK)) if opts else 0
    return out[: max(_ISMCTS_BRANCH + n_attacks, 1)]


def _ensure_expanded(node: _ISNode, select: SelectData, state: State | None, rng: random.Random) -> None:
    if node.expanded:
        return
    if select is None or not select.option:
        node.expanded = True
        return
    # Non-root: rank candidates by heuristic prior, not raw option index order.
    actions: list[list[int]] = []
    if select.maxCount == 1 and select.minCount <= 1:
        scored_opts: list[tuple[float, list[int]]] = []
        for i in range(len(select.option)):
            a = [i]
            scored_opts.append((_action_prior(select, state, a, rng), a))
        scored_opts.sort(key=lambda x: x[0], reverse=True)
        actions = [a for _, a in scored_opts[:_ISMCTS_BRANCH]]
        try:
            heur = choose_action(select, state, rng)
            if heur not in actions:
                actions = [heur] + actions
        except Exception:
            pass
    else:
        actions = _candidate_actions(select, state, rng)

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
    PUCT with adversarial tree semantics.
    Root-to-move: maximize root Q. Opponent-to-move: minimize root Q via -Q.
    Acting player is taken from search-state yourIndex (not ply parity).
    """
    best_key: tuple[int, ...] | None = None
    best_score = -1e18
    sqrt_n = math.sqrt(max(node.N, 1))
    for key, child in node.children.items():
        q_root = child.W / child.N if child.N > 0 else 0.0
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
        print(f"[ismcts_v7] {msg}", flush=True)


def ismcts_choose(
    obs: Observation,
    decklist: list[int],
    rng: random.Random,
    budget_s: float,
    damage_override: dict[int, int] | None = None,
) -> list[int] | None:
    """
    Determinized ISMCTS. Returns None to trigger expectimax/heuristic fallback.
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
    heur = choose_action(select, state, rng, damage_override)
    root_actions = _root_actions(select, state, rng, heur, damage_override)
    if len(root_actions) <= 1:
        return heur

    root = _ISNode()
    for a in root_actions:
        key = tuple(a)
        root.priors[key] = _action_prior(select, state, a, rng, damage_override)
        root.untried.append(key)
    # Highest prior first for expansion order.
    root.untried.sort(key=lambda k: root.priors.get(k, 0.0), reverse=True)
    root.expanded = True

    deadline = time.time() + budget_s
    t0 = time.time()
    sims = 0
    depth_max = 0
    failures = 0

    while sims < _ISMCTS_SIM_CAP and time.time() < deadline:
        # Leave a small margin so we can clean up without overshooting overage.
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
                cur_player = (
                    sobs.current.yourIndex
                    if sobs.current is not None
                    else root_player
                )
                is_root_turn = cur_player == root_player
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

            # ROLLOUT (plies=0 → direct leaf eval; more sims per budget)
            value = _rollout(
                cur_ss, rng, deadline, _rollout_plies(), root_player
            )

            # BACKUP (single-agent view; evaluate_state already root-perspective)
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
    if root.children:
        dist = sorted(((k, c.N) for k, c in root.children.items()), key=lambda x: -x[1])
        dist_s = ",".join(f"{k}:{n}" for k, n in dist[:6])
    else:
        dist_s = ""
    _ismcts_log(
        f"sims={sims} depth_max={depth_max} used={used:.3f}/{budget_s:.3f} "
        f"root=[{dist_s}] failures={failures}"
    )

    if sims < _ISMCTS_MIN_SIMS or not root.children:
        return None  # expectimax fallback

    # Robust child: max visits; tie-break by Q then prior.
    best_key: tuple[int, ...] | None = None
    best_n = -1
    best_q = -1e18
    for key, child in root.children.items():
        q = child.W / child.N if child.N else -1e18
        if child.N > best_n or (child.N == best_n and q > best_q):
            best_n = child.N
            best_q = q
            best_key = key
    if best_key is None:
        return None

    # Calibrated root guard vs heuristic anchor (v5 shipped thresholds).
    heur_key = tuple(heur)
    if heur_key in root.children and best_key != heur_key:
        heur_child = root.children[heur_key]
        heur_n = heur_child.N
        heur_q = heur_child.W / max(heur_child.N, 1)
        min_visits = max(30, int(sims * 0.10))
        if best_n < min_visits:
            _ismcts_log(
                f"RootGuard: best_n={best_n} < min_visits={min_visits}, "
                f"keeping heuristic {heur}"
            )
            return heur
        if heur_n >= 10 and best_q < heur_q - 0.08:
            _ismcts_log(
                f"RootGuard: best_q={best_q:.3f} < heur_q={heur_q:.3f}-0.08, "
                f"keeping heuristic {heur}"
            )
            return heur

    _ismcts_log(
        f"choose={best_key} sims={sims} depth={depth_max} "
        f"used={used:.3f}s top_N={best_n} top_Q={best_q:.3f}"
    )
    return list(best_key)


def search_choose(
    obs: Observation, decklist: list[int], rng: random.Random, budget_s: float
) -> list[int] | None:
    """Primary: ISMCTS. Fallback: v3 expectimax. None => heuristic."""
    t0 = time.time()
    # Engine-truth damage for the ATTACK options of this MAIN select, computed
    # once and shared by the heuristic anchor, the PUCT priors, the lethal check
    # and the expectimax fallback so they cannot disagree with each other.
    damage_override: dict[int, int] | None = None
    try:
        probe_deadline = t0 + min(_PROBE_BUDGET_FRAC * budget_s, 1.5)
        damage_override = _attack_damage_table(
            obs, decklist, rng, probe_deadline, probe=budget_s >= _PROBE_MIN_BUDGET_S
        )
    except Exception:
        damage_override = None
        try:
            search_end()
        except Exception:
            pass
    left = max(0.05, budget_s - (time.time() - t0))

    try:
        choice = ismcts_choose(obs, decklist, rng, left, damage_override)
        if choice is not None:
            return choice
    except Exception:
        try:
            search_end()
        except Exception:
            pass
    # Spend remaining budget on the proven expectimax policy.
    rem = max(0.05, (budget_s - (time.time() - t0)) * 0.5)
    try:
        return _expectimax_choose(obs, decklist, rng, rem, damage_override)
    except Exception:
        try:
            search_end()
        except Exception:
            pass
        return None


# ---------------------------------------------------------------- entry point


def agent(obs_dict: dict) -> list[int]:
    global _OUR_DECK
    obs: Observation = to_observation_class(obs_dict)
    if obs.select is None:
        _OUR_DECK = read_deck_csv()
        _profile_deck(_OUR_DECK)
        return _OUR_DECK

    if _OUR_DECK is None:
        try:
            _OUR_DECK = read_deck_csv()
        except Exception:
            _OUR_DECK = list(_EMERGENCY_DECK)
        _profile_deck(_OUR_DECK)

    try:
        choice = search_choose(obs, _OUR_DECK, _rng, _time_budget(obs_dict))
        if choice is not None:
            return choice
    except Exception:
        try:
            search_end()
        except Exception:
            pass

    try:
        return choose_action(obs.select, obs.current, _rng)
    except Exception:
        # Absolute last resort: always return something legal.
        sel = obs.select
        n = len(sel.option)
        k = max(sel.minCount, min(sel.maxCount, 1))
        return list(range(min(k, n)))
