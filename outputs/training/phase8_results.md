# Phase 8 difficulty controls and selected-map style calibration

## Controlled decoder results

| Model | Subset | Loss | EOS F1 | Side acc. | Type acc. | Position exp. MAE | Width MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| v2 | all | 2.5266 | 0.1894 | 0.7733 | 0.7608 | 1.1251 | 0.2697 |
| v2 | focus | 2.5928 | 0.1812 | 0.7763 | 0.7575 | 1.1290 | 0.2939 |
| v10 | all | 2.4412 | 0.2036 | 0.7727 | 0.7656 | 1.1234 | 0.2614 |
| v10 | focus | 2.5033 | 0.1746 | 0.7699 | 0.7614 | 1.1272 | 0.2852 |
| v11 | all | 2.4439 | 0.2002 | 0.7731 | 0.7668 | 1.1228 | 0.2593 |
| v11 | focus | 2.5063 | 0.1887 | 0.7717 | 0.7638 | 1.1267 | 0.2839 |
| v12 | all | 2.4055 | 0.2294 | 0.7766 | 0.7693 | 1.1230 | 0.2589 |
| v12 | focus | 2.4723 | 0.2020 | 0.7752 | 0.7664 | 1.1271 | 0.2827 |

v10 injects integer and optional Ranked exact level through decoder memory. v11 moves the level condition to decoder token inputs. v12 additionally injects Ranked/class/left Region/right Region directly while retaining hard Region legality.

On the focus test subset, disabling v12 level features changes EOS F1 from 0.2020 to 0.1829. Disabling the new direct metadata embeddings has little effect because the same metadata already enters planner memory and Region is enforced by hard decoding.

## Selected style set

The usable set contains 51 charts: 26 Ranked-style and 25 Unranked-style. Annihilator is excluded because its source XML is empty. 风屿 uses the user-confirmed integer level 18 override. Training metadata remains unchanged for style-group exceptions.

A pre-adjustment v2/v11 blind pack was generated and then deleted after visual review confirmed severe deterministic geometry collapse. It must not be used for style judgments.

## Decision

Use v12 as the current controllable checkpoint. Its required inputs are audio, Ranked/Unranked, difficulty class, integer level, left Region and right Region; Ranked exact level is optional and carries an explicit availability mask. Keep v2 as the blind style baseline until reviews are returned.
