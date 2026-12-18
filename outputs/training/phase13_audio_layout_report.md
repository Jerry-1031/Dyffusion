# Phase 13 audio onset layout report (2026-07-20)

## Outcome

v17-5000 的累计配额修复通过编译和测试，但自由生成仍无法同时满足局部正侧结合与合理全曲 side 比例。v18 将 onset 三面布局从自由 decoder 历史中解耦，改为音频对齐的 64 类联合布局头；再以 validation 的 Region 组合统计校准 deterministic decision threshold。

当前无训练或生成进程运行。`F:\dym` 源数据未修改。

## Current candidate

- Checkpoint: `D:\Dyffusion\runs\sparse_decoder_v18_audio_onset_layout\checkpoint_0001000.pt`
- Config: `configs/sparse_decoder_v18_audio_onset_layout.yaml`
- Calibration: `configs/audio_onset_layout_calibration_v18.json`
- Probe directory: `outputs/training/phase13_v18_final_probe/`
- XML validator: 3 files, 0 errors, 0 warnings
- Test suite: 31 passed

v15 strong remains the human-reviewed baseline. v18 has not yet been manually played.

## Probe metrics

| Chart | Front/Left/Right | Chord onset | Front+side | Side-only | Max side-only run | MIXER same-side multi |
|---|---:|---:|---:|---:|---:|---:|
| Emptiness | 1430/385/128 | 26.8% | 22.2% | 12.2% | 4 | 0% |
| Alb | 1280/346/336 | 19.1% | 16.6% | 23.2% | 7 | 0% |
| Angel's Salad | 2281/219/215 | 30.3% | 21.0% | 0.20% | 1 | 0% |

## Rejected paths

- v17-5000 with no pair-budget influence: Alb collapsed to 100% front.
- v17-5000 with cumulative pair scheduling: MIXER legality improved, but Alb side-only remained 43.1% and long side-only runs remained.
- v18-1000 without decision calibration: PAD/MULTI produced almost no side events.
- One global `side_bias=0.95`: fixed PAD/MULTI but made Alb 62% side-only; rejected.
- v19 weighted audio-layout training: side recall improved only 69.5% to 70.4% by step 500; stopped.
- Validation-fitted `3+` multiplicity bias `+0.40`: made Angel's Salad 14.1% triple chords; default is 0.

## Next work

1. Manually review the three Region-calibrated v18 XML files.
2. If local layout is accepted, improve chord recall/multiplicity without increasing MIXER same-side chords.
3. Implement overlapping-window planner probability aggregation and learned anchor correction for missed/extra onsets.
4. Keep v18 calibration conditional only on Region metadata; do not tune against listening-set target charts.
