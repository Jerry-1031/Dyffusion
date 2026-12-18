# Phase 7 optional same-song reference experiment

v9 adds a 25-dimensional, absolute-millisecond sibling-chart summary to decoder memory. The planner remains audio-only, and 65% reference dropout preserves reference-free inference.

## Paired sibling-capable test subset

| Model | Reference | Loss | Position expectation MAE | Width MAE | Side acc. | Type acc. |
|---|---|---:|---:|---:|---:|---:|
| v2 | no | 2.5174 | 1.1253 | 0.2074 | 0.7721 | 0.7505 |
| v9_no_reference | no | 2.4389 | 1.1237 | 0.1987 | 0.7785 | 0.7608 |
| v9_with_reference | yes | 2.4382 | 1.1236 | 0.1999 | 0.7800 | 0.7591 |

v9 without reference improves several teacher-forcing metrics over v2, which is consistent with continued fine-tuning. Enabling the reference changes metrics only at noise scale and is directionally mixed.

## Full-song free run

Lapis MEGA generated 910 events with GIGA as sibling reference. With and without reference, timing F1, side/type counts, and width MAE were identical. Position MAE changed from 1.0159 to 1.0151.

## Planner anchor relaxation

The default 0 ms path is event-for-event regression exact. A blended +/-40 ms search left 20 ms F1 unchanged at 0.581 but introduced one simultaneous overlap. A decoder-dominant upper-bound run collapsed 20 ms F1 to 0.134. Inference-only relaxation is therefore kept disabled. A future correction model must be trained against noisy planner anchors.

## Decision

Do not promote v9 as a reference-conditioned model. Keep the data, dropout, CLI, and paired-evaluation infrastructure. If reference conditioning is revisited, preserve individual events with a sequence encoder and explicit cross-attention instead of compressing each 20 ms bin into one additive vector.
