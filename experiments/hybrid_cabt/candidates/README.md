# Phase B candidate registry

Baseline is `agents/v7`; it is not modified by these experiments.

## `v7_eval_balanced`

- Source: `agents/v7/main.py` and `agents/v7/deck.csv`
- Change: board/value evaluator weights emphasize prize race, damaged high-prize
  active threat, ready energy, and bench development; hand size is down-weighted.
- Lethal: optional gate only (`CABT_EVAL_LETHAL=1`); default is not mandatory.
- Search: baseline v7 ISMCTS/search budgets.

## `v7_beam10`

- Source: `agents/v7/main.py` and `agents/v7/deck.csv`
- Change: wider ISMCTS root/expansion beam (10), deeper fallback planning (3),
  wider fallback branch (7), fewer fallback determinizations (8) to stay within
  the same decision budget.
- Lethal: unchanged v7 conservative visible-state feature.

Both candidates use only `cg.api` observations and legal search sessions. No
visualize payload, hidden hand, hidden deck order, or opponent template is used.
