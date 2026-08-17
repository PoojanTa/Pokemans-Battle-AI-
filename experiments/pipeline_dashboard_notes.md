# Pipeline research dashboard

Interactive evidence-only canvas for the AZ / ISMCTS stack (research, not submission polish). Spatial / isometric processing view so you can see the real eval path.

## How to open the viz

1. In Cursor: **Ctrl+Shift+P** → run **`View: Open Canvas`**
2. Choose / open:
   `C:\Users\POOJAN\.cursor\projects\c-Users-POOJAN-E-Project-Kaggle-The-Pok-mon-Company-pokemon-tcg-ai-battle\canvases\az-ismcts-pipeline-dashboard.canvas.tsx`
3. Do **not** double-click the `.tsx` source expecting the live app — that opens the file editor, not the canvas.

Optional browser CSS-3D companion (same numbers, tilted floor):

`experiments/pipeline_3d_preview.html` — open in any browser.

## Current scores (Kaggle API 2026-08-13 late)

Competition: `pokemon-tcg-ai-battle`. **2 active slots.** Displayed skill ≈ **best of the two actives**.

| Ref | Agent | publicScore | Role |
|-----|--------|-------------|------|
| **55490379** | az v6 **Full-AZ net-ON** | **600.0** seed | Fresh; local gate **42–30** vs net-off |
| **55488189** | az v5 net-OFF | **462.4** aged | Prior research ship |
| 55487447 | az v4 net-ON (harmful) | **439.3** | Displaced |
| 55299656 | Aug-6 peak | **769.2** | Held historically, not in 2-actives |

## Full-AZ v6 (this session)

- High-budget ISMCTS teacher (1.0–1.2s), soft-π **65%**, filtered soft-only train → v_corr **0.584**
- Root prior blend **0.50**, value **0.0**, `CABT_AZ_NET` default **1**
- Local: net-on **42–30 (58.3%)** vs net-off @ N=72; **12–12** vs v7; verify sims **615**; 0 INVALID
- Notes: `experiments/alphazero_full_notes.md`
- Backup: `submission/submission_az_v5_netoff.tar.gz`, ship tar `submission_az_v6_fullaz.tar.gz`

## Data sources (embedded in canvas; no live fetch)

- `experiments/gap_analysis_v5.md`
- `experiments/alphazero_full_notes.md`
- `agents/az/net.py` — `CABT_AZ_NET` default **1**
- `agents/az/rl_prior.py` — root scope, prior 0.50 / value 0.0
- Kaggle API submissions list (scores above)

## What the spatial viz shows

- Isometric depth cascade: Deck → Encode → Heuristic → ISMCTS → Net (bypassed) → Leaf → Expectimax → Action → Ladder
- **Live path** highlight: net OFF, belief OFF, adaptive ISMCTS, expectimax fallback
- **Contrast mode**: net-ON (harmful) vs net-OFF (shipped) through the same architecture
- Click a stage → what it does, quality, bottleneck grade, last A/B evidence
- Score panel with the live numbers above
- A/B tab: net-on 10–22 vs net-off (N=32); sims 399 vs 955 @1.2s

## Implemented (summary)

1. **Shipped net-OFF** (55488189) — heuristic-prior ISMCTS, weights not packed, belief OFF, Water Mega
2. **`CABT_AZ_NET` default 0** in `agents/az/net.py` so repo matches ship
3. Why: same-search A/B net-on **10–22** vs net-off; compute steal **399 vs 955** sims
4. JAX GPU train on Kaggle P100 **succeeded** — weights still harmful imitation traj, **not shipped**
5. Diagnostics: `az_diag.py`, `CABT_AZ_LOG`, verify/h2h dumps

## Caveats

- publicScore drift ±70–150
- Local N≪200 often inconclusive (Wilson); N=32 net-on vs net-off did **not** cross 50% — decisive
- Unknown stays unknown
