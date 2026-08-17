# Phase B final architecture decision

## Release decision

Keep `agents/v7` as the baseline/release artifact. Neither Phase B candidate
cleared an adoption gate, and no baseline file, deck, or submission archive was
overwritten.

The baseline source hashes for this run were:

- `main.py`: `3C1829C93CF0E4F089057FD81DC9939DAF0929C7E4300179304657972FFA03F9`
- `deck.csv`: `C81C9B2798402A06402B402FF1A35093EAB47B264E9F8004F378C5547A6DAB7F9`

## Tested combinations

1. `v7_eval_balanced`: a prize/threat/board evaluator reweighting with lethal
   disabled as a mandatory cascade. The candidate tied v7 20-20 in 40 direct
   CABT games. Its 12-game opponent checks were 7-5 vs Grimm, 8-4 vs Tusk,
   and 4-8 vs `az_netoff`. These are diagnostic panel results, not promotion
   evidence.
2. `v7_beam10`: ISMCTS branch 10 plus deeper/wider fallback search. It lost
   the direct gate 19-21 (47.5%) and is rejected.

All games completed with zero INVALID/errors. The direct gates used seat
swapping, CABT, and a `CABT_BUDGET_CAP=0.6` local runtime cap. The baseline
reference was 50.0% against `v7_eval_balanced` and 52.5% against `v7_beam10`;
the candidate maximum was 50.0%, so the best candidate delta was 0 pp.

## Retained policy

Retain v7's information-safe determinization, conservative visible lethal
feature, conditional attack-damage model, and existing ISMCTS budget. Lethal
remains a gated feature, not a blind mandatory attack rule. No candidate
`submission.tar.gz` was produced because no candidate beat baseline gates.
