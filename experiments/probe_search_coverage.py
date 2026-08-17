"""How often is search actually used, and why is it skipped?"""
from __future__ import annotations

import importlib.util
import os
import sys
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sample_submission", "sample_submission"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

AGENT = os.path.join(ROOT, "agents", "v2")
spec = importlib.util.spec_from_file_location("probe_v2", os.path.join(AGENT, "main.py"))
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)

with open(os.path.join(AGENT, "deck.csv"), encoding="utf-8") as f:
    deck = [int(x) for x in f.read().split() if x.strip()]
v2._OUR_DECK = list(deck)
v2._profile_deck(list(deck))

stats = Counter()
opt_hist = Counter()
main_opts = []


def wrapped(obs_dict):
    if obs_dict.get("select") is None:
        return list(deck)
    obs = v2.to_observation_class(obs_dict)
    sel, st = obs.select, obs.current
    n = len(sel.option)
    opt_hist[min(n, 40)] += 1
    is_main = sel.type == v2.SelectType.MAIN or sel.context == v2.SelectContext.MAIN
    if is_main:
        main_opts.append(n)
    if not obs.search_begin_input:
        stats["skip_no_begin_input"] += 1
    elif n <= 1:
        stats["skip_single_option"] += 1
    elif n > v2._SEARCH_MAX_OPTIONS:
        stats["skip_too_many_options"] += 1
        if is_main:
            stats["skip_too_many_options_MAIN"] += 1
    else:
        interesting = is_main or sel.context in (
            v2.SelectContext.SETUP_ACTIVE_POKEMON,
            v2.SelectContext.SWITCH,
            v2.SelectContext.TO_ACTIVE,
            v2.SelectContext.ATTACK,
        )
        stats["searched" if interesting else "skip_not_interesting"] += 1
    return v2.agent(obs_dict)


os.chdir(AGENT)
from kaggle_environments import make  # noqa: E402

for _ in range(6):
    make("cabt", debug=True).run([wrapped, "first"])

total = sum(stats.values())
print("decision outcomes over 6 games:")
for k, n in stats.most_common():
    print(f"  {k:28s} {n:5d}  ({n / max(total,1):.1%})")
print(f"  total                        {total}")
if main_opts:
    main_opts.sort()
    print(
        f"\nMAIN option counts: n={len(main_opts)} min={main_opts[0]} "
        f"median={main_opts[len(main_opts)//2]} p90={main_opts[int(len(main_opts)*0.9)]} "
        f"max={main_opts[-1]}"
    )
    over = sum(1 for x in main_opts if x > v2._SEARCH_MAX_OPTIONS)
    print(f"MAIN decisions with >{v2._SEARCH_MAX_OPTIONS} options: {over} ({over/len(main_opts):.1%})")
