# Phase 5: Full-song count calibration and geometry ablation

## Full-song count calibration

The B-2000 planner was evaluated over complete validation and test songs using the same 8-second windows, 6-second stride and midpoint ownership used by generation. A `15+` count class is treated as 15 for inference, while totals and burst labels use uncapped canonical events.

Validation selected:

- count method: argmax;
- fine probability threshold: `0.45`;
- global planner scale: `0.7981009521`.

| Split | WMAPE | Correlation | Mean predicted/target | Total bias |
|---|---:|---:|---:|---:|
| validation | 22.83% | 0.649 | 1.101 | +3 events |
| held-out test | 22.77% | 0.738 | 0.993 | -10,959 events (-6.6%) |

Burst charts remain systematically underestimated because one 20 ms bin cannot predict more than the `15+` class representative: test burst mean ratio is `0.712`.

## Metadata count prior

A ridge log-count prior was fitted only on train rows using audio duration, difficulty class/value, ranked status and left/right Region. Its output was blended with calibrated planner count; validation selected planner weight `0.125` and metadata-prior weight `0.875`.

| Split | Planner WMAPE | Metadata WMAPE | Blended WMAPE | Blended correlation |
|---|---:|---:|---:|---:|
| validation | 22.83% | 18.25% | 18.18% | 0.796 |
| held-out test | 22.77% | 15.99% | 15.97% | 0.890 |

On held-out `first death`, raw planner count was 960, scaled planner count 766, metadata prior 650, blended count 664 and target count 665. The generated full chart therefore contains 664 semantic events with `+/-20 ms` F1 `0.665`; deterministic XML contains 797 game-note assets and parses successfully.

Recommended automatic-count invocation adds:

```text
--count-calibration configs/full_song_planner_count_calibration.json
--count-prior configs/full_song_count_prior.json
```

Explicit user game-note count and ratios still take precedence and bypass automatic total-count estimation.

## Continuous-position v6

v6 warm-started from v2-1000 and added a bounded scalar position regression head while retaining the flat classification head for autoregressive context.

- Held-out test classification-expectation MAE: `1.124`.
- Held-out test continuous MAE: `1.122`.
- Controlled `first death` full-song position MAE: `1.126`, versus v2 `1.039`.

The tiny teacher-forcing gain did not survive free running. v6 is a negative experiment and v2 remains primary. The next geometry experiment should represent multiple modes, such as coarse classification plus residual or a mixture distribution, rather than a single continuous mean.

## Decision

- Use the metadata/planner blend for automatic event-count suggestions.
- Keep explicit user count as the reliable production control.
- Keep sparse decoder v2-1000 as primary.
- Do not run the budget warm-start or another scalar position regression experiment.
- Next: multi-modal geometry, candidate sampling/reranking and broader full-song evaluation.
