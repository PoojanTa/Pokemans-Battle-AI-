"""Adaptive ISMCTS decision procedure (forked from agents/v7)."""
from __future__ import annotations

import math
import os
import random
import time

from cg.api import (
    Observation,
    OptionType,
    SelectContext,
    SelectData,
    SelectType,
    State,
    search_begin,
    search_end,
    search_release,
    search_step,
)

from belief import fill_hidden
from heuristics import (
    _ISMCTS_BRANCH,
    _ISMCTS_C_PUCT,
    _ISMCTS_LOG_ENV,
    _ISMCTS_MIN_SIMS,
    _ISMCTS_ROLLOUT_ENV,
    _ISMCTS_ROLLOUT_PLIES,
    _ISMCTS_SIM_CAP,
    _PROBE_BUDGET_FRAC,
    _PROBE_MIN_BUDGET_S,
    _SEARCH_BRANCH,
    _SEARCH_MAX_OPTIONS,
    _attack_damage_table,
    _board_features,
    _candidate_actions,
    _expectimax_choose,
    _indices_of,
    _score_main_option,
    choose_action,
    evaluate_state,
)
from rl_prior import action_prior as _action_prior
from rl_prior import blend_leaf_value as _blend_leaf_value
from rl_prior import set_root_net_context as _set_root_net_context

# Re-bind name used inside extracted body
_fill_hidden = fill_hidden

# Last root visit distribution over singleton option indices (Phase C targets).
# Cleared each call; set when ISMCTS returns a real search choice.
LAST_VISIT_PI: list[float] | None = None
# Compact diagnostics for the most recent ismcts_choose (no hot-loop I/O).
LAST_SEARCH_META: dict = {"ran": False, "sims": 0, "path": "", "used_s": 0.0, "budget_s": 0.0, "failures": 0}


def last_visit_pi() -> list[float] | None:
    return LAST_VISIT_PI


def _diag(path: str, **kwargs) -> None:
    try:
        import az_diag

        az_diag.record_search(path=path, **kwargs)
    except Exception:
        pass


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


def _progressive_widening() -> bool:
    raw = os.environ.get("CABT_PROGRESSIVE_WIDENING", "")
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _pw_limit(visits: int, available: int) -> int:
    """Cheap square-root progressive widening for non-root decision nodes."""
    if available <= 0:
        return 0
    # Keep one action available initially, then grow sublinearly.  The cap is
    # deliberately conservative because heuristic ranking already filters the
    # legal action set before this point.
    return min(available, max(1, 1 + int(1.5 * math.sqrt(max(visits, 0)))))


def _squash_value(raw: float) -> float:
    """Map evaluate_state (~±1e6 terminal, ~hundreds midgame) to [-1, 1].

    Scale 800 (was 400 in v4) preserves separation across 2–4 prize swings.
    """
    if raw >= 1e5:
        return 1.0
    if raw <= -1e5:
        return -1.0
    return math.tanh(raw / 800.0)


def _leaf_value(state: State | None, root_player: int) -> float:
    """Heuristic leaf blended with network value when weights are loaded."""
    raw = _squash_value(evaluate_state(state, root_player))
    try:
        return _blend_leaf_value(raw, state)
    except Exception:
        return raw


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
    if _progressive_widening():
        # On the first call retain only the current PW frontier.  Later calls
        # append newly admitted actions without discarding existing children.
        available = [k for _, k in scored]
        limit = _pw_limit(node.N, len(available) + len(node.children))
        admitted = max(0, limit - len(node.children))
        node.untried = available[:admitted]
    else:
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
        return _leaf_value(cur, root_player)
    if plies_left <= 0 or time.time() > deadline:
        return _leaf_value(cur, root_player)
    if obs.select is None or not obs.select.option:
        return _leaf_value(cur, root_player)

    try:
        action = choose_action(obs.select, cur, rng)
    except Exception:
        return _leaf_value(cur, root_player)
    try:
        nxt = search_step(search_state.searchId, action)
    except Exception:
        return _leaf_value(cur, root_player)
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
    global LAST_VISIT_PI, LAST_SEARCH_META
    LAST_VISIT_PI = None
    LAST_SEARCH_META = {"ran": False, "sims": 0, "path": "", "used_s": 0.0, "budget_s": float(budget_s), "failures": 0}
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
    # Net (if enabled) only at root by default — tree interiors stay cheap heur.
    _set_root_net_context(True)
    try:
        root_actions = _root_actions(select, state, rng, heur, damage_override)
        if len(root_actions) <= 1:
            LAST_SEARCH_META["path"] = "heur"
            return heur

        root = _ISNode()
        for a in root_actions:
            key = tuple(a)
            root.priors[key] = _action_prior(select, state, a, rng, damage_override)
            root.untried.append(key)
        # Highest prior first for expansion order.
        root.untried.sort(key=lambda k: root.priors.get(k, 0.0), reverse=True)
        root.expanded = True
    finally:
        _set_root_net_context(False)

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
                if _progressive_widening():
                    _ensure_expanded(node, sobs.select, sobs.current, rng)
                    if node.untried:
                        break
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
        # Soft policy target: visit counts over singleton option indices.
        n_opt = len(select.option)
        visits = [0.0] * n_opt
        total_n = 0.0
        for key, child in root.children.items():
            if len(key) == 1 and 0 <= key[0] < n_opt:
                visits[key[0]] = float(child.N)
                total_n += float(child.N)
        if total_n > 0.0:
            LAST_VISIT_PI = [v / total_n for v in visits]
    else:
        dist_s = ""
    _ismcts_log(
        f"sims={sims} depth_max={depth_max} used={used:.3f}/{budget_s:.3f} "
        f"root=[{dist_s}] failures={failures}"
    )
    LAST_SEARCH_META.update(
        {"ran": True, "sims": int(sims), "used_s": float(used), "budget_s": float(budget_s), "failures": int(failures)}
    )

    if sims < _ISMCTS_MIN_SIMS or not root.children:
        LAST_SEARCH_META["path"] = "shallow"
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
            LAST_SEARCH_META["path"] = "guard"
            return heur
        if heur_n >= 10 and best_q < heur_q - 0.08:
            _ismcts_log(
                f"RootGuard: best_q={best_q:.3f} < heur_q={heur_q:.3f}-0.08, "
                f"keeping heuristic {heur}"
            )
            LAST_SEARCH_META["path"] = "guard"
            return heur

    _ismcts_log(
        f"choose={best_key} sims={sims} depth={depth_max} "
        f"used={used:.3f}s top_N={best_n} top_Q={best_q:.3f}"
    )
    LAST_SEARCH_META["path"] = "ismcts"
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
            meta = LAST_SEARCH_META
            path = str(meta.get("path") or ("ismcts" if meta.get("ran") else "heur"))
            _diag(
                path,
                sims=int(meta.get("sims") or 0),
                budget_s=float(meta.get("budget_s") or left),
                used_s=float(meta.get("used_s") or 0.0),
                failures=int(meta.get("failures") or 0),
            )
            return choice
    except Exception:
        _diag("exception")
        try:
            search_end()
        except Exception:
            pass
    # Spend remaining budget on the proven expectimax policy.
    rem = max(0.05, (budget_s - (time.time() - t0)) * 0.5)
    meta = LAST_SEARCH_META
    _diag(
        "expectimax",
        sims=int(meta.get("sims") or 0),
        budget_s=float(meta.get("budget_s") or left),
        used_s=float(meta.get("used_s") or 0.0),
        failures=int(meta.get("failures") or 0),
    )
    try:
        return _expectimax_choose(obs, decklist, rng, rem, damage_override)
    except Exception:
        _diag("exception")
        try:
            search_end()
        except Exception:
            pass
        return None


