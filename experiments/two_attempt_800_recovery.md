# Two-attempt 800 recovery

Date: 2026-08-15/16. Scores are Kaggle API observations and can continue to move.

## Ground truth before recovery

- Daily limit API initially reported `numToday=0`, `numAllowedNow=5`.
- Historical refs remain `55299656 = 769.2` and `55299335 = 754.1`.
- Settled recent refs were observation model `55502590 = 431.3`, L4
  `55491266 = 413.9`, Full-AZ `55490379 = 469.2`, and net-off
  `55488189 = 436.6`.
- The exact archived peak-lineage candidate is
  `submission/submission_v7.tar.gz`, SHA256
  `3D9F6BF5BF0AA696BF1B50FA1F3B91BADAA6715DFC35BE4B79BB14C38854C821`.
  Its `main.py` and `deck.csv` hashes exactly match `agents/v7`; it is the
  monolithic network-free heuristic ISMCTS with the Water Mega deck. Notes and
  archive timestamp identify it as the Aug-6 v7 backup, but Kaggle does not
  expose the old raw payload, so exact ref-to-file identity cannot be proven.
- The prior current payload was backed up as
  `submission/submission_pre_recovery_55502590_backup.tar.gz`, SHA256
  `F6B4F7E81D550964F4BCA316C5C086B6325D2AB0820CA88DBBEC703991AA2750`.

## Root cause

Recent packages structurally departed from the peak artifact: modular
observation/RL code and, in some versions, network inference replaced the
monolithic v7 policy. Measured net inference stole simulations and lost
same-search gates; template belief poisoned determinizations; the bounded
observation model's earlier 18-14 result was weak-confidence and did not
transfer to the settled ladder (`431.3`). The active slots displaced the old
peak refs. Exact v7 also no longer reproduces its old rating, so ladder
population/pairing drift is an additional real factor, not a reason to call
fresh 600 a success.

## Local recovery panel

All games used paired seats/seeds and had zero errors, INVALIDs, or timeouts.
The main cap was 1.2 seconds; the final probe used 2.5 seconds.

| Matchup | Result for first agent |
|---|---:|
| peak v7 vs observation model, N=16 | 11-5 (68.8%) |
| peak v7 vs net-off, N=16 | 10-6 (62.5%) |
| peak v7 vs L4, N=16 | 6-10 (37.5%) |
| peak v7 vs Grimm-family deck, N=8 | 5-3 (62.5%) |
| peak v7 vs Great Tusk-family deck, N=8 | 4-4 (50.0%) |
| observation model vs Grimm-family deck, N=8 | 4-4 (50.0%) |
| observation model vs Great Tusk-family deck, N=8 | 2-6 (25.0%) |
| peak v7 vs observation model at 2.5s, N=8 | 6-2 (75.0%) |

Total: 88 games, zero invalid/error. Small per-match Wilson intervals cross
50%, but the broad direction rejects observation model promotion and supports
v7 over net-off. L4's 10-6 is not enough to overcome its settled 413.9.
Existing deck variants `v7_w6a/b` also failed to establish superiority over
v7 across repeated N=200 runs, so there was no honest distinct deck candidate.

## Submissions and coordination issue

- Ref `55533428`: exact archived v7 restoration submitted after verification
  PASS (4 games, zero INVALID/TIMEOUT/ERROR, worst episode 176.4s). It seeded
  at 600.0 and had moved to **510.6** by the final poll. This is not recovery.
- Ref `55533362`: an undescribed concurrent submission appeared four minutes
  before the v7 submit. It moved from 464.9 to **630.2**.
- Ref `55533613`: another undescribed concurrent submission appeared during
  the local panel and was **759.4** at the final poll.

This worker issued only ref `55533428`. Nevertheless, Kaggle reports
`numToday=3`: concurrent submitters exceeded the user's maximum of two new
submissions. No further submission was made. The two undescribed refs cannot
be mapped honestly to local artifacts from Kaggle metadata alone.

## Outcome and blocker

800 was not achieved at the final poll. Best fresh observed score is 759.4,
which is below 800 and not yet demonstrated settled. The blocker is the lack
of a distinct candidate that beats v7 broadly: observation, RL, templates,
progressive widening, softmax, and tested deck variants all fail either local
or settled-ladder evidence. The next credible lever is a policy-aware
constructed deck with its own matching heuristics, evaluated against v7 and
the broad deck panel before any future quota is spent.
