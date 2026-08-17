"""Fixed-size state/action encoders for AlphaZero-style policy+value.

Pure Python floats — no torch/numpy required at inference.
Legal-action masking is applied by the caller (only encode legal options).
"""
from __future__ import annotations

from typing import Any, Sequence

from cg.api import Option, OptionType, SelectContext, SelectData, SelectType, State

# Keep in sync with rl/model_def.py / exported weights.
STATE_DIM = 48
ACTION_DIM = 24
MAX_CARD_ID = 2000

_OPT_TYPE_N = 17
_SEL_TYPE_N = 11
_CTX_BUCKETS = 16


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


def _safe(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _prizes_left(player) -> int:
    if player is None:
        return 6
    if player.prize is not None:
        return len(player.prize)
    return int(getattr(player, "prizeCount", 6) or 6)


def _energy_count(poke) -> int:
    if poke is None:
        return 0
    return len(poke.energies) if poke.energies else 0


def _hp_frac(poke) -> float:
    if poke is None or not poke.maxHp:
        return 0.0
    return _clamp01(float(poke.hp) / float(poke.maxHp))


def _card_norm(cid: int | None) -> float:
    if cid is None:
        return 0.0
    return _clamp01(float(int(cid)) / float(MAX_CARD_ID))


def _one_hot(idx: int, n: int) -> list[float]:
    out = [0.0] * n
    if 0 <= idx < n:
        out[idx] = 1.0
    return out


def encode_state(state: State | None, root_player: int | None = None) -> list[float]:
    """Dense state vector from public board (root-player perspective)."""
    feat = [0.0] * STATE_DIM
    if state is None:
        return feat
    try:
        yi = int(state.yourIndex) if root_player is None else int(root_player)
        me = state.players[yi]
        opp = state.players[1 - yi]
    except Exception:
        return feat

    my_active = me.active[0] if me.active and me.active[0] is not None else None
    opp_active = opp.active[0] if opp.active and opp.active[0] is not None else None

    my_prizes = float(_prizes_left(me))
    opp_prizes = float(_prizes_left(opp))
    my_bench = float(len(me.bench or []))
    opp_bench = float(len(opp.bench or []))
    my_hand = float(len(me.hand) if me.hand is not None else (me.handCount or 0))
    opp_hand = float(opp.handCount or 0)
    my_deck = float(me.deckCount or 0)
    opp_deck = float(opp.deckCount or 0)
    my_e = float(_energy_count(my_active))
    opp_e = float(_energy_count(opp_active))
    my_hp = _hp_frac(my_active)
    opp_hp = _hp_frac(opp_active)

    my_bench_hp = 0.0
    my_bench_e = 0.0
    for p in me.bench or []:
        my_bench_hp += _hp_frac(p)
        my_bench_e += float(_energy_count(p))
    opp_bench_hp = 0.0
    opp_bench_e = 0.0
    for p in opp.bench or []:
        opp_bench_hp += _hp_frac(p)
        opp_bench_e += float(_energy_count(p))

    turn = float(getattr(state, "turn", 0) or 0)
    to_move = 1.0 if int(state.yourIndex) == yi else 0.0

    vals = [
        my_prizes / 6.0,
        opp_prizes / 6.0,
        (opp_prizes - my_prizes) / 6.0,
        my_hp,
        opp_hp,
        my_e / 5.0,
        opp_e / 5.0,
        my_bench / 5.0,
        opp_bench / 5.0,
        my_hand / 10.0,
        opp_hand / 10.0,
        my_deck / 60.0,
        opp_deck / 60.0,
        my_bench_hp / 5.0,
        opp_bench_hp / 5.0,
        my_bench_e / 10.0,
        opp_bench_e / 10.0,
        min(turn, 40.0) / 40.0,
        to_move,
        _card_norm(getattr(my_active, "id", None) if my_active else None),
        _card_norm(getattr(opp_active, "id", None) if opp_active else None),
        1.0 if my_active is not None else 0.0,
        1.0 if opp_active is not None else 0.0,
        float(getattr(state, "result", -1) if getattr(state, "result", -1) is not None else -1) / 2.0,
    ]
    # Soft bag-of-cards from hand (first 12 slots hashed).
    hand_ids = [c.id for c in (me.hand or [])][:12]
    bag = [0.0] * 12
    for i, cid in enumerate(hand_ids):
        bag[i] = _card_norm(cid)
    vals.extend(bag)

    # Pad / truncate to STATE_DIM.
    for i, v in enumerate(vals[:STATE_DIM]):
        feat[i] = float(v)
    return feat


def _resolve_card_id(opt: Option, select: SelectData, state: State | None) -> int | None:
    if opt.cardId:
        return int(opt.cardId)
    if state is None:
        return None
    # Best-effort: CARD options sometimes only carry area/index.
    try:
        if opt.type == OptionType.CARD and opt.index is not None:
            me = state.players[state.yourIndex]
            area = opt.area
            idx = int(opt.index)
            area_name = getattr(area, "name", str(area) if area is not None else "")
            if area_name == "HAND" or str(area_name).endswith("HAND"):
                if me.hand and 0 <= idx < len(me.hand):
                    return int(me.hand[idx].id)
    except Exception:
        return None
    return None


def encode_action(
    select: SelectData,
    state: State | None,
    action: Sequence[int],
    heur_prior: float = 0.05,
) -> list[float]:
    """Dense action features for a single legal multi-index choice."""
    feat = [0.0] * ACTION_DIM
    if select is None or not action:
        feat[0] = float(heur_prior)
        return feat
    opts = select.option or []
    i0 = int(action[0])
    opt = opts[i0] if 0 <= i0 < len(opts) else None
    otype = int(opt.type) if opt is not None else 0
    stype = int(select.type) if select.type is not None else 0
    ctx = int(select.context) if select.context is not None else 0

    oh = _one_hot(otype, _OPT_TYPE_N)
    # Pack: first 17 = option type one-hot, then scalars.
    for j, v in enumerate(oh[:17]):
        feat[j] = v
    feat[17] = _clamp01(stype / max(_SEL_TYPE_N - 1, 1))
    feat[18] = _clamp01((ctx % _CTX_BUCKETS) / float(_CTX_BUCKETS))
    feat[19] = _clamp01(len(action) / 5.0)
    feat[20] = _clamp01(i0 / max(len(opts) - 1, 1)) if opts else 0.0
    cid = _resolve_card_id(opt, select, state) if opt is not None else None
    feat[21] = _card_norm(cid)
    feat[22] = _clamp01(float(heur_prior))
    # Multi-select density.
    feat[23] = _clamp01(float(select.minCount) / 5.0) if select else 0.0
    return feat


def encode_legal_batch(
    select: SelectData,
    state: State | None,
    actions: Sequence[Sequence[int]],
    heur_priors: Sequence[float] | None = None,
) -> tuple[list[float], list[list[float]]]:
    """Return (state_vec, list of action_vecs) for legal actions."""
    s = encode_state(state)
    avecs: list[list[float]] = []
    for i, a in enumerate(actions):
        hp = 0.05 if heur_priors is None else float(heur_priors[i])
        avecs.append(encode_action(select, state, a, hp))
    return s, avecs
