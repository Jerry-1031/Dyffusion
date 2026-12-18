# Auxiliary tempo-map inference prototype

This experiment estimates a local tempo curve from Dynamite XML onset times
and the corresponding audio. It does not modify `F:\dym`, the source XML, or
the canonical integer-millisecond dataset.

## Sample and blind evaluation

The first sample is `steganography` (`6674c204f0680b773ec07ea6`). Its local
osu! chart contains 28 uninherited timing points and is used only after
inference as evaluation ground truth. The inference inputs are:

- Dynamite XML onset times converted to absolute milliseconds.
- Audio onset strength from the Dynamite full-track MP3.
- The XML base BPM as the initial prior.

The prototype calculates local autocorrelation likelihoods for candidate BPMs,
then applies a continuity-aware Viterbi track. It runs three comparable modes:
audio-only, XML-only, and fused XML+audio.

## Octave policy

BPM half/double ambiguity is acceptable for the training rhythm clock. The
primary auxiliary tempo is repeatedly doubled or halved until it lies in
`[120, 240)`:

```text
80 -> 160
260 -> 130
300 -> 150
55 -> 220
```

The raw inferred BPM remains in the sidecar for audit. Integer `time_ms` stays
authoritative for events and XML export.

## Result

On the chart-active interval of `steganography`:

| Input | Canonical BPM median error | Within 5% |
|---|---:|---:|
| Audio only | 1.0 BPM | 71.7% |
| XML only | 1.5 BPM | 63.0% |
| XML + audio | 1.5 BPM | 73.1% |

The fused raw-BPM median error is 3 BPM. It recovers the major stable sections
and much of the gradual tempo change, but still contains octave choices and
short false segments.

Beat phase is not reliable enough for a hard target. After allowing a constant
audio-version shift during evaluation, the canonical beat grid reaches only
`F1=0.379` at `+/-35 ms`. Therefore:

- Approved: confidence-weighted canonical local BPM as a soft auxiliary input
  or auxiliary loss.
- Not approved: hard snapping, hard beat-phase labels, rewriting event times,
  or replacing the integer-millisecond representation.

## Files

- `infer_tempo_map.py`: reproducible inference and evaluation.
- `test_infer_tempo_map.py`: octave normalization and evaluation unit tests.
- `output/steganography/rhythm_sidecar.json`: prototype sidecar.
- `output/steganography/evaluation_report.json`: complete metrics and ground
  truth timing points.
- `output/steganography/tempo_comparison.png`: inferred versus ground-truth
  tempo curves.

Run from the repository root:

```powershell
D:\Dyffusion\venv\Scripts\python.exe work\tempo_map_inference\infer_tempo_map.py
D:\Dyffusion\venv\Scripts\python.exe work\tempo_map_inference\test_infer_tempo_map.py -v
```

The next iteration should improve change-point cleanup and beat phase with a
stronger pretrained beat/downbeat activation model, then evaluate on additional
manually checked variable-tempo songs before any dataset-wide generation.

## Full-set off-grid prevalence

`audit_offgrid_prevalence.py` scans all 4032 rhythm charts from 3111 songs. A
single absolute residual is not enough to identify variable tempo: some fixed
charts use a globally shifted grid, and some use a stable finer grid such as
1/96. The audit therefore:

1. Counts each unique `m_time` once.
2. Removes the dominant fixed 1/48-grid phase.
3. Tests circular phase harmonics 1-12 to recognize stable finer grids.
4. Marks a likely variable-grid candidate only when at least 50 unique times,
   at least 20% of unique times exceed 0.1 tick residual, and no harmonic has
   concentration of 0.80 or higher.

| Scope | Noticeable off-grid | Strong upper bound | Likely variable grid |
|---|---:|---:|---:|
| Charts | 254 / 4032 (6.30%) | 170 / 4032 (4.22%) | 137 / 4032 (3.40%) |
| Songs | 219 / 3111 (7.04%) | 145 / 3111 (4.66%) | 113 / 3111 (3.63%) |

For songs, changing the harmonic threshold from 0.60 to 0.95 moves the likely
variable estimate from 2.28% to 4.08%. This remains a candidate detector:
free timing, unusual subdivisions, corrupt base BPM, or harmonics above 12 can
still be included.

The majority is clearly stable. After phase adjustment, 84.2% of songs have no
unique time above 0.1 tick residual, 89.2% have at most 1% such times, and 92.9%
have at most 5%.

Outputs are under `output/offgrid_audit/`, including full chart/song tables,
threshold sensitivity tables, and separate likely-variable candidate lists.
