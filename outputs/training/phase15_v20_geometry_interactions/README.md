# Phase 15 v20 geometry-interaction probe

## Training

- Config: `configs/sparse_decoder_v20_geometry_interactions.yaml`
- Initialization: `D:/Dyffusion/runs/sparse_decoder_v18_audio_onset_layout/checkpoint_0001000.pt`
- New optimizer run: 2000 steps, output checkpoint `D:/Dyffusion/runs/sparse_decoder_v20_geometry_interactions/checkpoint_0002000.pt`
- Training-side auxiliary losses use teacher-forced target pairs that are spatially disjoint. They penalize predicted overlap for simultaneous same-side pairs, mixed-type simultaneous pairs, same-side Tap-Tap/Hold-Hold pairs within 500 ms, and Chain/non-Chain/Chain sandwiches within 1000 ms. Source overlaps remain valid negatives-excluded examples; Chain-Chain repeats are excluded.
- Recalibrated layout biases: `configs/audio_onset_layout_calibration_v20.json`

Validation geometry losses at steps 1 -> 2000:

| loss | step 1 | step 2000 |
|---|---:|---:|
| simultaneous non-overlap | 0.795 | 0.371 |
| mixed-type non-overlap | 0.452 | 0.278 |
| Tap/Hold repeat non-overlap | 0.875 | 0.458 |

## Generated charts

All XML and JSON sidecars are in this directory. Generation used checkpoint 2000, two candidates, v20 layout calibration, `side_width_scale=2.0`, stochastic geometry (`position_temperature=0.25`, `width_temperature=1.0`, `geometry_top_p=0.95`) and the current light inference penalties.

| file | source style / Region | events | game notes | chord onsets | same-time overlap | Tap/Hold repeat overlap |
|---|---|---:|---:|---:|---:|---:|
| `emptiness.xml` | Ranked, MIXER/PAD | 1952 | 1971 | 0.272 | 0.112 | 0.185 |
| `babel.xml` | Ranked, PAD/PAD | 1776 | 1799 | 0.248 | 0.037 | 0.143 |
| `alb.xml` | Ranked, MIXER/MIXER | 1968 | 1969 | 0.187 | 0.000 | 0.222 |
| `angels_salad.xml` | Unranked, MULTI/MULTI | 2732 | 2855 | 0.306 | 0.146 | 0.199 |
| `9th5in.xml` | Unranked, PAD/MIXER | 2146 | 2308 | 0.310 | 0.230 | 0.258 |

## Validation and audits

- `xml_validation.json`: 5 files, 0 semantic errors, 0 warnings.
- `geometry_interactions.json`: XML-left-boundary interval audit; Chain-Chain is not part of the Tap/Hold repeat metric.
- `pattern_repetition.json`: position-repeat and type-run audit.
- `region_layout_patterns.json`: Region-conditioned chord, front/side and side-only audit.
- `emptiness_v18_v20_geometry.json`: direct Emptiness comparison. Same-time overlap fell from `0.231` to `0.112`; Tap/Hold short-repeat overlap fell from `0.417` to `0.185`; Chain sandwich overlap fell from `1.0` to `0.167`.

These are screening metrics only. The next decision is manual playability review of the five XML files, especially the amount of multi-note onsets and whether PAD/MULTI side passages remain sparse enough.
