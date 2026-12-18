# Phase 14 geometry sampling report (2026-08-10)

## Finding

The apparent v17/v18 position collapse was primarily a generation-parameter mismatch. v16's accepted probe used:

- `position_temperature=0.25`
- `width_temperature=1.0`
- `geometry_top_p=0.95`

The v17/v18 probes used zero geometry temperatures and therefore selected position argmax/expectation. Their learned position head was not being sampled.

## Same-checkpoint probe

v18-1000 was regenerated for Emptiness with the v16 geometry parameters:

- XML: `outputs/training/phase14_v18_sampled_geometry_probe/emptiness.xml`
- JSON: `outputs/training/phase14_v18_sampled_geometry_probe/emptiness.json`
- position standard deviation: `1.073`
- exact geometry repeat rate: `0.120`

The corresponding v17-5000 probe has position standard deviation `1.071` and exact geometry repeat rate `0.104`. Both are no longer center-collapsed.

The pattern audit is `outputs/training/phase14_geometry_sampling_audit.json`. For reference, v16's exact position repeat rate is `33.7%`; sampled v17/v18 are `15.4%/17.7%`. This is a diagnostic, not proof of playability.

## Code change

`scripts/generate_full_song.py` now defaults to the v16 sampled geometry settings. All three flags remain explicitly overridable for deterministic tests.

## Remaining issue

The user still observes vertical runs in the v16 baseline. A same-checkpoint A/B with geometry sampling preserved found a good middle setting:

- baseline: exact position repeat `33.7%`, near repeat `37.8%`, same-position chord pair `34.3%`;
- strong `0.5/1.0`: exact repeat `5.6%`, same-position chord pair `0%`, too aggressive;
- medium `position_repeat_penalty=0.3`, `chord_position_penalty=0.6`: exact repeat `9.5%`, near repeat `12.8%`, same-position chord pair `2.8%`, close to selected-51 medians `8.0%/12.2%/2.4%`.

The medium A/B XML is `outputs/training/phase14_v16_repeat_penalty_medium/emptiness.xml`. `generate_full_song.py` now defaults to this medium setting together with v16 geometry sampling. Do not retrain v17/v18 solely for the former center-collapse observation.

## Geometry interaction correction

XML `position` is the note's left boundary. Same-side spatial overlap therefore uses interval intersection:

```text
max(pos1, pos2) < min(pos1 + wid1, pos2 + wid2)
```

Equal endpoints only touch and do not overlap. The short-interval "bullet" penalty applies only to overlapping same-type `Tap -> Tap` and `Hold -> Hold` events within 500 ms. Short-interval `Chain -> Chain` is valid chart writing and must not receive this repeat penalty. The separate `Chain -> non-Chain -> Chain` sandwich penalty remains available for the manually observed blue-around-red pattern.
