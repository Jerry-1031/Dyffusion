# Dyffusion processed dataset v1

- Source (read-only): `F:\dym`
- Output: `D:\Dyffusion\processed\v1`
- Total XML: 4304
- Eligible charts: 4040
- Excluded charts: 264
- Eligible song groups: 3117
- Split seed: 20260892

## Splits

| Split | Songs | Charts |
|---|---:|---:|
| train | 2929 | 3797 |
| validation | 94 | 124 |
| test | 94 | 119 |

## Files

- `chart_manifest.csv`: all source XML and exclusion reasons.
- `train_manifest.csv`: eligible charts with fixed split and source hashes.
- `excluded_charts.csv`: excluded charts only.
- `events/<prefix>/<cid>.json.gz`: canonical events without XML note IDs.
- `exact_audio_duplicates.csv`: exact SHA-256 duplicates for audit only; no merging or split changes.
- `audio_audit_cache.json`: audio SHA-256 and ffprobe results for reproducible reruns.
- `dataset_summary.json`: complete counts and label distributions.

Hold events store `duration_raw` and `duration_ticks_48`; SUB and XML note IDs are omitted. Source files are never modified.
