# Phase 4: Full-song generation and budget conditioning

## Implemented

- Deterministic absolute-time windows at requested aligned start times.
- 8-second windows with 6-second stride and midpoint ownership boundaries.
- Exact conversion from user game-note count to semantic Tap/Hold/Chain events; Hold consumes two game notes.
- Exact legal side/type transportation budgets under PAD/MIXER/MULTI constraints.
- Global planner-slot ranking, full-song quota inference, overlap-safe stitching and deterministic XML export.
- Eight-dimensional remaining-budget state for event count, game notes, three sides and three note types.

Primary generator: `scripts/generate_full_song.py`.

## Held-out full-song diagnostics

| Checkpoint / chart | Budget source | Events | Game notes | +/-20 ms F1 | Matched side/type | Position MAE |
|---|---|---:|---:|---:|---:|---:|
| v2 / `first death` | reference high-level counts only | 665 | 684 | 0.665 | 0.912 / 0.710 | 1.039 |
| v4 / `first death` | reference high-level counts only | 665 | 684 | 0.665 | 0.912 / 0.708 | 1.088 |
| v2 / `first death` | planner-inferred | 942 | 1107 | 0.671 | 0.666 / 0.505 | 1.031 |
| v2 / `Kung-gu Empire` | reference high-level counts only | 413 | 448 | 0.354 | timing only | - |

`Kung-gu Empire` is a density stress case: 216 events occur in one second near the start and one 20 ms bin contains 11 events. It exposes count-head underestimation and is not representative of ordinary charts.

For both controlled `first death` runs, event count, game-note count, front/left/right counts, Tap/Hold/Chain counts and XML asset count are exact. The cleaning-stage canonical parser reads the generated v2 and v4 XML with zero errors and recovers all semantic events.

Planner-only layout quotas prevent the earlier all-front-Tap collapse, but planner count calibration remains weak: `first death` is overestimated from 665 target events to 942 generated events. User-provided count remains the reliable mode.

## Budget-conditioned decoder v4

Checkpoint: `D:\Dyffusion\runs\sparse_decoder_v4_budget\checkpoint_0001000.pt`.

Held-out test teacher-forcing accuracy changed from v2 to v4 as follows:

- delta / offset / residual: `0.542/0.665/0.524` -> `0.547/0.668/0.526`.
- side / type: `0.773/0.761` -> `0.780/0.765`.
- position expectation MAE: `1.125` -> `1.126`.

The small teacher-forcing gain did not improve controlled full-song free-running output. v2 remains the primary decoder; v4 is retained as a neutral/negative ablation. A zero-initialized v2 warm-start configuration is available as `configs/sparse_decoder_v5_budget_warm.yaml`, but should not be run until geometry and count calibration priorities are decided.

## Next

1. Recalibrate or retrain the planner count head, especially multi-event bins and burst density.
2. Replace flat position classification with coarse+residual or continuous bounded geometry.
3. Add multi-candidate sampling and reranking using legality, budget, density and musical alignment scores.
4. Validate several ordinary full songs plus variable-tempo candidates before any human-facing quality claim.
