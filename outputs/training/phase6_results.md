# Phase 6 geometry experiments

Primary decoder remains `D:\Dyffusion\runs\sparse_decoder_v2\checkpoint_0001000.pt`.

## v7 coarse + residual position

The warm-start hierarchical head did not improve geometry. Held-out test hierarchical position MAE was `1.259` versus the original categorical expectation `1.123`. Controlled `first death` full-song position MAE was `1.067` versus v2 `1.039`. v7 is a negative experiment and is not promoted.

## v8 current-layout-conditioned geometry

v8 factors geometry after the current side/type decision. It conditions position and width on the Region- and budget-constrained side/type selected for that event. The new embeddings are zero-initialized and the run warm-starts from v2.

Held-out test position expectation MAE changed from `1.125` to `1.123`. Width MAE improved from `0.270` to `0.247`.

| Test chart | +/-20 ms F1 | v2 position MAE | v8 position MAE | v8 - v2 |
|---|---:|---:|---:|---:|
| first death | 0.665 | 1.039 | 1.034 | -0.005 |
| Confession (MUSYNC edit) | 0.665 | 1.194 | 1.196 | +0.002 |
| Scarlet | 0.558 | 1.190 | 1.182 | -0.008 |
| Urania | 0.376 | 1.187 | 1.186 | -0.001 |

Four-chart mean position MAE changed from `1.152` to `1.150`. This is directionally positive but too small and inconsistent to replace v2.

## Multi-candidate sampling

`generate_full_song.py` now supports deterministic multi-candidate geometry sampling while preserving exact count/layout budgets and Region legality. Default one-candidate inference is event-for-event identical to the previous v2 path.

For `first death`, eight candidates at temperature 0.7 had oracle position MAE `1.318`; temperature 0.25 had oracle `1.248`. Both are worse than deterministic expectation `1.039`. Direct categorical sampling is therefore not a useful candidate strategy yet; retain the infrastructure for a future learned geometry proposal or critic.

## Decision

- Keep v2 as the primary full-song decoder.
- Archive v7 as negative.
- Retain v8 as a marginal, architecturally sound ablation; do not promote without broader or human-playability gains.
- Do not enable geometry sampling by default.
- Next geometry work should use a learned proposal/critic or reference-chart conditioning, not another scalar regressor or naive categorical sampling.
