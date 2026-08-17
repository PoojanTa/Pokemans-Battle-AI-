"""Generate candidate deck.csv files and agent dirs for A/B testing.

Each agent dir gets a copy of the chosen main.py plus its own deck.csv, so
scripts/h2h.py can pit deck against deck with the play policy held constant.

W4 (`--sweep`): enumerate decks along a turns-to-first-attack objective,
Monte-Carlo score them, validate the top-N, and materialize agent dirs.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
import sys
from collections import Counter
from dataclasses import dataclass

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sample_submission", "sample_submission"))

from cg.api import all_card_data  # noqa: E402
from cg.game import battle_finish, battle_start  # noqa: E402

# card ids ------------------------------------------------------------------
E_GRASS, E_FIRE, E_WATER, E_LIGHT, E_PSY, E_FIGHT, E_DARK, E_METAL = 1, 2, 3, 4, 5, 6, 7, 8

KORAIDON_EX = 979
ZANGOOSE_EX = 1002
BOUFFALANT_EX = 631
MEGA_KANGASKHAN_EX = 756
SNOVER = 722
MEGA_ABOMASNOW_EX = 723
KYOGRE = 721
KYUREM_EX = 509
ZACIAN_EX = 336
GENESECT_EX = 547
REGISTEEL_EX = 988
REGICE_EX = 944
REGIROCK_EX = 447
RIOLU = 677
MEGA_LUCARIO_EX = 678
MEGA_ZYGARDE_EX = 1056
POWERGLASS = 1163

CYRANO = 1205
LILLIE = 1227
IRIS = 1208
BOSS = 1182
WAITRESS = 1235
ULTRA_BALL = 1121
POKEGEAR = 1122
SWITCH = 1123
NIGHT_STRETCHER = 1097
ENERGY_RETRIEVAL = 1118
MEGA_SIGNAL = 1145
MAX_BELT = 1158

# Floor for energy density — §6.6 / §4.5: cutting below ~28 starves 2–3-energy
# attackers in this format. Sweep never emits low-energy "constructed" lists.
MIN_ENERGY = 28

DECKS: dict[str, list[tuple[int, int]]] = {
    # Mono-Fighting / colorless basics. Every Pokemon is a Basic ex that can
    # attack for 3 energy, so the agent never has to plan an evolution.
    "koraidon": [
        (KORAIDON_EX, 4),
        (ZANGOOSE_EX, 4),
        (BOUFFALANT_EX, 4),
        (CYRANO, 4),
        (LILLIE, 4),
        (IRIS, 3),
        (BOSS, 4),
        (ULTRA_BALL, 4),
        (POKEGEAR, 4),
        (SWITCH, 3),
        (NIGHT_STRETCHER, 3),
        (ENERGY_RETRIEVAL, 2),
        (MAX_BELT, 1),
        (E_FIGHT, 16),
    ],
    # Colorless Mega Kangaskhan: 300 HP, ~250 avg damage for 3 energy of ANY
    # type, and draws 2 cards a turn from the Active Spot.
    "kanga": [
        (MEGA_KANGASKHAN_EX, 4),
        (ZANGOOSE_EX, 4),
        (BOUFFALANT_EX, 4),
        (MEGA_SIGNAL, 4),
        (CYRANO, 3),
        (LILLIE, 4),
        (IRIS, 3),
        (BOSS, 4),
        (ULTRA_BALL, 4),
        (POKEGEAR, 3),
        (SWITCH, 3),
        (NIGHT_STRETCHER, 3),
        (MAX_BELT, 1),
        (E_FIGHT, 16),
    ],
    # Same archetype as the packaged deck, but built properly: 12 Basics
    # instead of 6 and 14 energy instead of 33.
    "waterfix": [
        (SNOVER, 4),
        (MEGA_ABOMASNOW_EX, 4),
        (KYOGRE, 4),
        (KYUREM_EX, 4),
        (MEGA_SIGNAL, 4),
        (LILLIE, 4),
        (WAITRESS, 3),
        (CYRANO, 3),
        (BOSS, 4),
        (ULTRA_BALL, 4),
        (SWITCH, 2),
        (NIGHT_STRETCHER, 3),
        (POKEGEAR, 1),
        (MAX_BELT, 1),
        (E_WATER, 15),
    ],
    # Metal basics. Zacian ex hits for 210 base, which doubles to 420 against
    # the Metal-weak Mega Abomasnow archetype, and Steel Armament fetches its
    # own energy. Every Pokemon is a Basic ex, so Cyrano finds all of them.
    "zacian": [
        (ZACIAN_EX, 4),
        (GENESECT_EX, 4),
        (REGISTEEL_EX, 4),
        (CYRANO, 4),
        (LILLIE, 4),
        (IRIS, 3),
        (BOSS, 4),
        (ULTRA_BALL, 4),
        (POKEGEAR, 4),
        (SWITCH, 3),
        (NIGHT_STRETCHER, 3),
        (ENERGY_RETRIEVAL, 2),
        (MAX_BELT, 1),
        (E_METAL, 16),
    ],
    # Mega Lucario ex: 340 HP and 270 damage for only two Fighting energy --
    # the cheapest big hit in the pool -- backed by Koraidon ex as a repeatable
    # attacker for the turns Mega Brave is locked out.
    "lucario": [
        (RIOLU, 4),
        (MEGA_LUCARIO_EX, 4),
        (KORAIDON_EX, 4),
        (ZANGOOSE_EX, 4),
        (MEGA_SIGNAL, 4),
        (CYRANO, 3),
        (LILLIE, 4),
        (IRIS, 3),
        (BOSS, 4),
        (ULTRA_BALL, 4),
        (POKEGEAR, 3),
        (SWITCH, 2),
        (NIGHT_STRETCHER, 2),
        (MAX_BELT, 1),
        (E_FIGHT, 14),
    ],
    # Basic-only version of the Abomasnow profile: 310 HP, 200 damage and the
    # same -30 damage reduction, with no evolution line to assemble.
    "zygarde": [
        (MEGA_ZYGARDE_EX, 4),
        (KORAIDON_EX, 4),
        (ZANGOOSE_EX, 4),
        (MEGA_SIGNAL, 4),
        (CYRANO, 3),
        (LILLIE, 4),
        (IRIS, 3),
        (BOSS, 4),
        (ULTRA_BALL, 4),
        (POKEGEAR, 3),
        (SWITCH, 3),
        (NIGHT_STRETCHER, 3),
        (MAX_BELT, 1),
        (E_FIGHT, 16),
    ],
    # --- Round 2: keep the sample deck's high energy density -----------------
    # Finding: with no energy acceleration and a 3-energy attack, you must
    # attach every single turn forever, so ~30 energy is correct and cutting to
    # 15 starves the attacker. These decks fix consistency WITHOUT cutting
    # energy.
    #
    # Sample archetype + 2 more Basics and 2 fewer energy.
    "abom3": [
        (SNOVER, 4),
        (MEGA_ABOMASNOW_EX, 4),
        (KYOGRE, 4),
        (MEGA_SIGNAL, 4),
        (LILLIE, 4),
        (WAITRESS, 4),
        (CYRANO, 2),
        (BOSS, 2),
        (MAX_BELT, 1),
        (E_WATER, 31),
    ],
    # Sample archetype + 10 Basics (25.9% mulligan vs 46.9%), 29 energy.
    "abom4": [
        (SNOVER, 4),
        (MEGA_ABOMASNOW_EX, 4),
        (KYOGRE, 4),
        (KYUREM_EX, 2),
        (MEGA_SIGNAL, 4),
        (LILLIE, 4),
        (WAITRESS, 4),
        (CYRANO, 2),
        (BOSS, 2),
        (MAX_BELT, 1),
        (E_WATER, 29),
    ],
    # Mega Lucario ex attacks for only two energy, so it comes online a full
    # turn earlier than any 3-energy attacker and still hits for 270.
    "lucario2": [
        (RIOLU, 4),
        (MEGA_LUCARIO_EX, 4),
        (KORAIDON_EX, 4),
        (MEGA_SIGNAL, 4),
        (LILLIE, 4),
        (WAITRESS, 4),
        (CYRANO, 2),
        (BOSS, 2),
        (MAX_BELT, 1),
        (E_FIGHT, 31),
    ],
    # All-Basic Metal: 12 Basics (19.1% mulligan) and sample-level energy
    # density. Zacian ex doubles to 420 against Metal-weak Mega Abomasnow.
    "zacian2": [
        (ZACIAN_EX, 4),
        (GENESECT_EX, 4),
        (REGISTEEL_EX, 4),
        (LILLIE, 4),
        (WAITRESS, 4),
        (CYRANO, 4),
        (BOSS, 2),
        (MAX_BELT, 1),
        (E_METAL, 33),
    ],
}


# ---------------------------------------------------------------------------
# W4 tempo sweep — turns-to-first-attack Monte Carlo (§6.4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TempoLine:
    """Minimal attacker profile for opening-hand MC (no engine)."""

    name: str
    energy_id: int
    # Basics that can sit as Active on turn 1.
    basics: frozenset[int]
    # Stage-1 attackers keyed by the Basic they evolve from.
    evo_from: dict[int, int]  # evo_id -> basic_id
    evo_search: frozenset[int]  # e.g. Mega Signal
    # Cheapest attack cost on the primary attacker (typed energy).
    # Mega Abomasnow Hammer-lanche = 2; Mega Lucario Mega Brave = 2;
    # Zacian Slashing Strike = 2 (MM● counts 2 typed + 1 colorless — we model
    # typed+colorless as energy_cost attachments of any basic energy).
    energy_cost: int
    # Prefer evolving before counting an "attack" (False for all-Basic lines).
    prefer_evo: bool
    # Optional: Basic that can attack without evolving (Kyogre Riptide = 1).
    basic_attack_cost: dict[int, int]  # basic_id -> cost; empty if none


# Lines that can actually pressure Mega Abomasnow (350 HP + Frost Barrier −30):
# Water Mega (ship), Fighting 270/2-energy, Metal Weakness 420.
WATER_LINE = TempoLine(
    name="water",
    energy_id=E_WATER,
    basics=frozenset({SNOVER, KYOGRE, KYUREM_EX, REGICE_EX}),
    evo_from={MEGA_ABOMASNOW_EX: SNOVER},
    evo_search=frozenset({MEGA_SIGNAL}),
    energy_cost=2,  # Hammer-lanche WW
    prefer_evo=True,
    basic_attack_cost={KYOGRE: 1, REGICE_EX: 4, KYUREM_EX: 2},
)
FIGHT_LINE = TempoLine(
    name="fight",
    energy_id=E_FIGHT,
    basics=frozenset({RIOLU, KORAIDON_EX, REGIROCK_EX}),
    evo_from={MEGA_LUCARIO_EX: RIOLU},
    evo_search=frozenset({MEGA_SIGNAL}),
    energy_cost=2,  # Mega Brave FF
    prefer_evo=True,
    basic_attack_cost={KORAIDON_EX: 2, REGIROCK_EX: 4},
)
METAL_LINE = TempoLine(
    name="metal",
    energy_id=E_METAL,
    basics=frozenset({ZACIAN_EX, GENESECT_EX, REGISTEEL_EX}),
    evo_from={},
    evo_search=frozenset(),
    energy_cost=2,  # Slashing Strike MM● — 2 typed + colorless from any
    prefer_evo=False,
    basic_attack_cost={ZACIAN_EX: 2, GENESECT_EX: 2, REGISTEEL_EX: 4},
)


def _spec_to_counter(spec: list[tuple[int, int]]) -> Counter:
    return Counter({cid: n for cid, n in spec if n > 0})


def _counter_to_list(cnt: Counter) -> list[int]:
    out: list[int] = []
    for cid, n in sorted(cnt.items()):
        out.extend([cid] * n)
    return out


def _energy_count(cnt: Counter) -> int:
    return sum(n for cid, n in cnt.items() if cid in (E_GRASS, E_FIRE, E_WATER, E_LIGHT, E_PSY, E_FIGHT, E_DARK, E_METAL))


def _infer_line(cnt: Counter) -> TempoLine:
    if cnt.get(MEGA_LUCARIO_EX, 0) or cnt.get(RIOLU, 0):
        return FIGHT_LINE
    if cnt.get(ZACIAN_EX, 0) or cnt.get(REGISTEEL_EX, 0):
        return METAL_LINE
    return WATER_LINE


def score_tempo(
    deck: list[int],
    *,
    line: TempoLine | None = None,
    trials: int = 10_000,
    seed: int = 20260803,
) -> dict[str, float]:
    """Estimate P(attack by turn 2/3) via opening-hand Monte Carlo.

    Model (intentionally coarse — ranking signal only):
      - Opening 7; mulligan iff zero Basics from `line.basics`.
      - Each turn: draw 1, manual-attach 1 energy if held, play Waitress
        (top-6 peek → attach energy if found), Mega Signal / evolve when
        legal, optional Powerglass end-of-turn attach from discard (rare
        pre-T3 because discard starts empty).
      - "Can attack" if (evolved attacker in play OR a basic with
        basic_attack_cost) and attached energy >= that attack's cost.
      - Going-first: no attack on turn 1 (standard TCG); T2/T3 only.
    """
    line = line or _infer_line(Counter(deck))
    rng = random.Random(seed)
    n = len(deck)
    assert n == 60

    mulligans = 0
    atk_by = {2: 0, 3: 0}

    for _ in range(trials):
        order = deck[:]
        rng.shuffle(order)
        hand = order[:7]
        library = order[7:]
        discard: list[int] = []

        def has_basic(cards: list[int]) -> bool:
            return any(c in line.basics for c in cards)

        if not has_basic(hand):
            mulligans += 1
            # One free reshuffle mulligan for scoring (engine allows more).
            order = deck[:]
            rng.shuffle(order)
            hand = order[:7]
            library = order[7:]
            if not has_basic(hand):
                continue  # brick — never attacks in window

        # Prefer evolution-line Basic as Active when present.
        evo_basics = {b for b in line.evo_from.values()}
        active_basic = None
        for pref in list(evo_basics) + list(line.basics):
            if pref in hand:
                hand.remove(pref)
                active_basic = pref
                break
        if active_basic is None:
            continue

        evolved = False
        energy_on_active = 0
        has_powerglass = False
        attacked_turn = None

        for turn in range(1, 4):
            if library:
                hand.append(library.pop(0))

            # Mega Signal: search evolution into hand if Active is the right Basic.
            if (
                not evolved
                and active_basic in evo_basics
                and any(c in line.evo_search for c in hand)
            ):
                for evo_id, need_basic in line.evo_from.items():
                    if need_basic == active_basic and evo_id in library:
                        for i, c in enumerate(hand):
                            if c in line.evo_search:
                                hand.pop(i)
                                break
                        library.remove(evo_id)
                        hand.append(evo_id)
                        rng.shuffle(library)
                        break

            # Evolve.
            if not evolved and active_basic in evo_basics:
                for evo_id, need_basic in line.evo_from.items():
                    if need_basic == active_basic and evo_id in hand:
                        hand.remove(evo_id)
                        evolved = True
                        break

            # Manual attach (1/turn).
            if line.energy_id in hand:
                hand.remove(line.energy_id)
                energy_on_active += 1

            # Waitress: peek top 6, attach one Basic Energy if found.
            if WAITRESS in hand:
                hand.remove(WAITRESS)
                peek = library[:6]
                library = library[6:]
                found = False
                kept: list[int] = []
                for c in peek:
                    if not found and c == line.energy_id:
                        energy_on_active += 1
                        found = True
                    else:
                        kept.append(c)
                library.extend(kept)
                rng.shuffle(library)

            # Play Powerglass onto Active (once).
            if POWERGLASS in hand and not has_powerglass:
                hand.remove(POWERGLASS)
                has_powerglass = True

            # Can we attack this turn?
            can = False
            if turn >= 2:  # no attack on turn 1 (going first)
                if evolved or not line.prefer_evo:
                    can = energy_on_active >= line.energy_cost
                if not can and active_basic in line.basic_attack_cost:
                    # Unevolved basic attacker (Kyogre / Zacian / Koraidon).
                    if (not line.prefer_evo) or (not evolved):
                        can = energy_on_active >= line.basic_attack_cost[active_basic]
                # If we prefer evo and have evolved, use evo cost only (above).
                if evolved:
                    can = energy_on_active >= line.energy_cost

            if can and attacked_turn is None:
                attacked_turn = turn

            # Powerglass: end of turn attach from discard (helps post-discard).
            if has_powerglass and line.energy_id in discard:
                discard.remove(line.energy_id)
                energy_on_active += 1

        if attacked_turn is not None and attacked_turn <= 2:
            atk_by[2] += 1
            atk_by[3] += 1
        elif attacked_turn is not None and attacked_turn <= 3:
            atk_by[3] += 1

    p2 = atk_by[2] / trials
    p3 = atk_by[3] / trials
    mull = mulligans / trials
    score = p2 * 3.0 + p3 * 1.0 - mull * 2.0
    return {
        "p_atk_t2": p2,
        "p_atk_t3": p3,
        "mulligan_rate": mull,
        "score": score,
        "line": line.name,
    }


def _clamp_counts(cnt: Counter, energy_id: int) -> Counter | None:
    """Enforce 60 cards, 4-of, ≤1 ACE, energy ≥ MIN_ENERGY by padding/cutting energy."""
    cards = {c.cardId: c for c in all_card_data()}
    # Drop non-positive.
    cnt = Counter({k: v for k, v in cnt.items() if v > 0})
    for cid, n in list(cnt.items()):
        c = cards.get(cid)
        if c is None:
            return None
        if int(c.cardType) != 5 and n > 4:
            cnt[cid] = 4
    # ACE SPEC ≤ 1 total.
    ace_ids = [cid for cid in cnt if cards[cid].aceSpec]
    ace_total = sum(cnt[i] for i in ace_ids)
    if ace_total > 1:
        # Keep Max Belt only.
        for i in ace_ids:
            if i != MAX_BELT:
                cnt[i] = 0
        cnt[MAX_BELT] = 1
        cnt = Counter({k: v for k, v in cnt.items() if v > 0})

    total = sum(cnt.values())
    if total < 60:
        cnt[energy_id] = cnt.get(energy_id, 0) + (60 - total)
    elif total > 60:
        # Cut energy first, then Waitress/Lillie, never cut below 1 of core.
        over = total - 60
        cut = min(over, max(0, cnt.get(energy_id, 0) - MIN_ENERGY))
        cnt[energy_id] = cnt.get(energy_id, 0) - cut
        over -= cut
        for fodder in (LILLIE, WAITRESS, CYRANO, BOSS, MEGA_SIGNAL):
            if over <= 0:
                break
            take = min(over, cnt.get(fodder, 0))
            cnt[fodder] = cnt.get(fodder, 0) - take
            over -= take
        if over > 0:
            return None
    cnt = Counter({k: v for k, v in cnt.items() if v > 0})
    if sum(cnt.values()) != 60:
        return None
    if _energy_count(cnt) < MIN_ENERGY:
        return None
    # Must have ≥1 Basic Pokémon.
    basics = sum(
        n
        for cid, n in cnt.items()
        if cards[cid].basic and int(cards[cid].cardType) == 0
    )
    if basics < 1:
        return None
    return cnt


def _variants_around(base: list[tuple[int, int]], energy_id: int, tag: str) -> list[tuple[str, list[tuple[int, int]]]]:
    """Structured tempo-axis edits around a competitive base list."""
    out: list[tuple[str, list[tuple[int, int]]]] = []
    base_cnt = _spec_to_counter(base)

    def emit(name: str, edits: dict[int, int]) -> None:
        cnt = Counter(base_cnt)
        for cid, delta in edits.items():
            cnt[cid] = cnt.get(cid, 0) + delta
        # Rebalance with energy.
        total = sum(v for v in cnt.values() if v > 0)
        cnt[energy_id] = cnt.get(energy_id, 0) + (60 - total)
        clamped = _clamp_counts(cnt, energy_id)
        if clamped is None:
            return
        spec = [(cid, n) for cid, n in sorted(clamped.items())]
        out.append((name, spec))

    emit(f"{tag}_base", {})

    # Extra-attach axis (Waitress / Powerglass / Regi).
    emit(f"{tag}_pg2", {POWERGLASS: 2, energy_id: -2})
    emit(f"{tag}_pg1", {POWERGLASS: 1, energy_id: -1})
    emit(f"{tag}_waitress_max", {WAITRESS: 4 - base_cnt.get(WAITRESS, 0)})
    # Boss pressure (already on ship) — more Boss, cut soft draw.
    emit(f"{tag}_boss4", {BOSS: 4 - base_cnt.get(BOSS, 0), LILLIE: -2})
    emit(f"{tag}_boss2pg2", {BOSS: max(0, 2 - base_cnt.get(BOSS, 0)), POWERGLASS: 2, LILLIE: -2})

    # More Basics → lower mulligan (tempo via not bricking).
    if energy_id == E_WATER:
        emit(f"{tag}_kyurem2", {KYUREM_EX: 2, energy_id: -2})
        emit(f"{tag}_regice2", {REGICE_EX: 2, energy_id: -2})
        emit(f"{tag}_regice2_pg2", {REGICE_EX: 2, POWERGLASS: 2, energy_id: -4})
        emit(f"{tag}_kyogre4", {KYOGRE: 4 - base_cnt.get(KYOGRE, 0)})
        emit(f"{tag}_signal4_boss4", {MEGA_SIGNAL: 4 - base_cnt.get(MEGA_SIGNAL, 0), BOSS: 4 - base_cnt.get(BOSS, 0), LILLIE: -2, energy_id: -2})
        emit(f"{tag}_pg2_boss4", {POWERGLASS: 2, BOSS: 4 - base_cnt.get(BOSS, 0), CYRANO: -2})
        emit(f"{tag}_regice4_waitress4", {REGICE_EX: 4, WAITRESS: 4 - base_cnt.get(WAITRESS, 0), KYOGRE: -base_cnt.get(KYOGRE, 0), CYRANO: -base_cnt.get(CYRANO, 0)})
    if energy_id == E_FIGHT:
        emit(f"{tag}_regirock2", {REGIROCK_EX: 2, energy_id: -2})
        emit(f"{tag}_regirock2_pg2", {REGIROCK_EX: 2, POWERGLASS: 2, energy_id: -4})
        emit(f"{tag}_koraidon4", {KORAIDON_EX: 4 - base_cnt.get(KORAIDON_EX, 0)})
        emit(f"{tag}_riolu4_pg2", {RIOLU: 4 - base_cnt.get(RIOLU, 0), POWERGLASS: 2, energy_id: -2})
        emit(f"{tag}_boss4_pg2", {BOSS: 4 - base_cnt.get(BOSS, 0), POWERGLASS: 2, LILLIE: -2, energy_id: -2})
    if energy_id == E_METAL:
        emit(f"{tag}_registeel4", {REGISTEEL_EX: 4 - base_cnt.get(REGISTEEL_EX, 0)})
        emit(f"{tag}_pg2", {POWERGLASS: 2, energy_id: -2})
        emit(f"{tag}_boss4_pg2", {BOSS: 4 - base_cnt.get(BOSS, 0), POWERGLASS: 2, CYRANO: -2, energy_id: -2})
        emit(f"{tag}_zacian4_regi4_w4", {ZACIAN_EX: 4, REGISTEEL_EX: 4, WAITRESS: 4, GENESECT_EX: 2, energy_id: 0})

    return out


def generate_tempo_candidates() -> list[tuple[str, list[tuple[int, int]]]]:
    """Enumerate tempo-axis decks; skip known-dead consistency/low-energy lines."""
    # Ship Water Mega + Boss (current v3 deck).
    ship_water: list[tuple[int, int]] = [
        (MAX_BELT, 1),
        (KYOGRE, 2),
        (SNOVER, 4),
        (MEGA_ABOMASNOW_EX, 4),
        (MEGA_SIGNAL, 4),
        (CYRANO, 2),
        (LILLIE, 4),
        (WAITRESS, 4),
        (BOSS, 2),
        (E_WATER, 33),
    ]
    # Prior best challenger (Fighting 2-energy 270).
    lucario2 = DECKS["lucario2"]
    zacian2 = DECKS["zacian2"]

    cands: list[tuple[str, list[tuple[int, int]]]] = []
    cands.extend(_variants_around(ship_water, E_WATER, "water"))
    cands.extend(_variants_around(lucario2, E_FIGHT, "lucario"))
    cands.extend(_variants_around(zacian2, E_METAL, "zacian"))

    # Deduplicate by multiset.
    seen: set[tuple[tuple[int, int], ...]] = set()
    uniq: list[tuple[str, list[tuple[int, int]]]] = []
    for name, spec in cands:
        key = tuple(sorted((cid, n) for cid, n in spec if n > 0))
        if key in seen:
            continue
        seen.add(key)
        uniq.append((name, spec))
    return uniq


def run_sweep(
    *,
    trials: int,
    top_n: int,
    source_main: str,
    prefix: str,
    seed: int,
    materialize: bool,
) -> int:
    cands = generate_tempo_candidates()
    print(f"W4 tempo sweep: {len(cands)} candidates, {trials} MC trials each")
    rows: list[dict] = []
    for name, spec in cands:
        deck = expand(spec)
        line = _infer_line(Counter(deck))
        metrics = score_tempo(deck, line=line, trials=trials, seed=seed)
        energy = _energy_count(Counter(deck))
        rows.append(
            {
                "name": name,
                "score": metrics["score"],
                "p_atk_t2": metrics["p_atk_t2"],
                "p_atk_t3": metrics["p_atk_t3"],
                "mulligan_rate": metrics["mulligan_rate"],
                "line": metrics["line"],
                "energy": energy,
                "spec": spec,
            }
        )
        print(
            f"  {name:<28} score={metrics['score']:.3f}  "
            f"P2={metrics['p_atk_t2']:.3f} P3={metrics['p_atk_t3']:.3f}  "
            f"mull={metrics['mulligan_rate']:.3f}  E={energy}  [{metrics['line']}]"
        )

    rows.sort(key=lambda r: r["score"], reverse=True)
    top = rows[:top_n]

    out_csv = os.path.join(ROOT, "experiments", "w4_tempo_sweep.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "rank",
                "name",
                "score",
                "p_atk_t2",
                "p_atk_t3",
                "mulligan_rate",
                "line",
                "energy",
            ],
        )
        w.writeheader()
        for i, r in enumerate(rows, 1):
            w.writerow(
                {
                    "rank": i,
                    "name": r["name"],
                    "score": f"{r['score']:.6f}",
                    "p_atk_t2": f"{r['p_atk_t2']:.6f}",
                    "p_atk_t3": f"{r['p_atk_t3']:.6f}",
                    "mulligan_rate": f"{r['mulligan_rate']:.6f}",
                    "line": r["line"],
                    "energy": r["energy"],
                }
            )
    print(f"wrote {out_csv}")

    print(f"\nTop {top_n}:")
    rc = 0
    for i, r in enumerate(top, 1):
        name = r["name"]
        deck = expand(r["spec"])
        print(f"  #{i} {name}  score={r['score']:.3f}")
        if not check(name, deck):
            rc = 1
            continue
        if materialize:
            out_dir = os.path.join(ROOT, "agents", f"{prefix}{name}")
            os.makedirs(out_dir, exist_ok=True)
            shutil.copyfile(source_main, os.path.join(out_dir, "main.py"))
            with open(os.path.join(out_dir, "deck.csv"), "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(str(c) for c in deck) + "\n")
            print(f"  -> {out_dir}")
    return rc


def expand(spec: list[tuple[int, int]]) -> list[int]:
    out: list[int] = []
    for cid, n in spec:
        out.extend([cid] * n)
    return out


def check(name: str, deck: list[int]) -> bool:
    cards = {c.cardId: c for c in all_card_data()}
    ok = True
    if len(deck) != 60:
        print(f"  [{name}] FAIL: {len(deck)} cards")
        ok = False
    cnt = Counter(deck)
    for cid, n in cnt.items():
        c = cards.get(cid)
        if c is None:
            print(f"  [{name}] FAIL: unknown id {cid}")
            ok = False
            continue
        if n > 4 and int(c.cardType) != 5:
            print(f"  [{name}] FAIL: {n}x {c.name} (limit 4)")
            ok = False
    aces = sum(n for cid, n in cnt.items() if cards.get(cid) and cards[cid].aceSpec)
    if aces > 1:
        print(f"  [{name}] FAIL: {aces} ACE SPEC cards")
        ok = False
    basics = sum(
        n for cid, n in cnt.items() if cards.get(cid) and cards[cid].basic and int(cards[cid].cardType) == 0
    )
    energy = sum(n for cid, n in cnt.items() if cards.get(cid) and int(cards[cid].cardType) in (5, 6))
    # P(no Basic in opening 7) with `basics` basics in 60 cards.
    mull = 1.0
    for i in range(7):
        mull *= (60 - basics - i) / (60 - i)
    if ok:
        try:
            _, start = battle_start(deck, deck)
            if start.errorPlayer >= 0:
                print(f"  [{name}] FAIL: engine rejected deck (errorPlayer={start.errorPlayer})")
                ok = False
            battle_finish()
        except Exception as exc:
            print(f"  [{name}] FAIL: battle_start {exc}")
            ok = False
    print(
        f"  [{name}] {'ok ' if ok else 'BAD'} basics={basics} energy={energy} "
        f"mulligan={mull:.1%} distinct={len(cnt)}"
    )
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-main", default=os.path.join(ROOT, "agents", "v2", "main.py"))
    ap.add_argument("--prefix", default="v2_")
    ap.add_argument("--only", default=None)
    ap.add_argument(
        "--sweep",
        action="store_true",
        help="W4: score tempo-axis candidates and materialize top-N agent dirs",
    )
    ap.add_argument("--trials", type=int, default=10_000, help="MC trials per deck (--sweep)")
    ap.add_argument("--top", type=int, default=10, help="Top-N decks to validate/materialize")
    ap.add_argument("--seed", type=int, default=20260803)
    ap.add_argument(
        "--no-materialize",
        action="store_true",
        help="Score/validate only; do not write agent dirs",
    )
    args = ap.parse_args()

    if args.sweep:
        # Deck is the variable; default policy is agents/v3.
        if args.prefix == "v2_" and os.path.abspath(args.source_main) == os.path.abspath(
            os.path.join(ROOT, "agents", "v2", "main.py")
        ):
            src = os.path.join(ROOT, "agents", "v3", "main.py")
            prefix = "v3_w4_"
        else:
            src = args.source_main
            prefix = args.prefix
        return run_sweep(
            trials=args.trials,
            top_n=args.top,
            source_main=src,
            prefix=prefix,
            seed=args.seed,
            materialize=not args.no_materialize,
        )

    names = [args.only] if args.only else list(DECKS)
    rc = 0
    for name in names:
        deck = expand(DECKS[name])
        if not check(name, deck):
            rc = 1
            continue
        out_dir = os.path.join(ROOT, "agents", f"{args.prefix}{name}")
        os.makedirs(out_dir, exist_ok=True)
        shutil.copyfile(args.source_main, os.path.join(out_dir, "main.py"))
        with open(os.path.join(out_dir, "deck.csv"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(str(c) for c in deck) + "\n")
        print(f"  -> {out_dir}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
