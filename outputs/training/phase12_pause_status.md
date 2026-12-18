# Phase 12 pause status (2026-07-18)

所有训练与生成进程已停止。`F:\dym` 源数据未修改。

## 人工结论

- Phase 11 `type_strong` 的位置与 Tap/Hold 打散力度可以；medium 改善不足。
- PAD/MULTI 侧面不应形成独立高频音流，应以单音或和正面配合为主。
- MIXER 可以快速写 Chain，但应尽量避免同侧同刻多押。
- 正常谱面一般不应有长纯侧段；左右可轮替，但正侧应有结合。
- 当前仍存在整体多押不足、planner 多采/漏采音和大多数谱面不可玩的问题。

## 已确认数据

`outputs/training/phase12_region_layout_pattern_audit.json` 对 4032 张训练谱、精选 51 张和 Phase 11 生成谱的审计确认：

- 精选谱 chord onset/event 为 `33.1%/53.5%`；旧生成只有 `17.2%-30.3%/29.4%-46.5%`。
- 精选谱纯侧 onset 为 `12.9%`；旧生成为 `20.8%-36.1%`。
- 精选 MIXER 同侧同刻多事件率 `0.02%`；旧生成为 `3.8%-5.5%`。
- Emptiness 旧生成 PAD 的 `<=125 ms` 快速侧面转移约 `37%`，精选 PAD 为 `14.7%`。

## Planner 长训结论

`D:/Dyffusion/runs/rhythm_absolute_ms_b_long/checkpoint_0002000.pt` 已保留。固定 seed、相同 validation 窗与原 B-2000 对比：

- AP: `0.7262 -> 0.7296`
- strict F1: `0.6875 -> 0.6879`
- `+/-5 ms` F1: `0.6976 -> 0.7012`

收益很小，已在 2000 step 停止，没有继续跑到 8000。单纯增加旧 planner 步数不是当前主解。

## v17 状态

训练在 step `5024` 停止，最新完整 checkpoint：

`D:/Dyffusion/runs/sparse_decoder_v17_joint_onset_layout/checkpoint_0005000.pt`

v17 新增：

- 64 类 onset-group 联合三面布局：每面 `0/1/2/3+`。
- 只在真实 onset 学习的 `1/2/3/4/5+` positive multiplicity head。
- MIXER 联合布局候选中同侧同刻最多 1 个事件。
- side/type 加权 loss 的推理 logit 校准。

v17-5000 teacher-forcing validation：

- loss: `3.2869`
- onset layout accuracy: `85.56%`
- onset side precision/recall: `89.84%/90.74%`
- pure-side accuracy: `92.03%`
- positive count accuracy: `70.82%`
- positive chord precision/recall: `64.75%/49.69%`

这些数字明显优于随机初始化和旧 chord recall，但不能证明自由生成可玩。

## 自由生成失败结论

`outputs/training/phase12_v17_2000_probe/` 只保留研究证据，不得放入当前试玩集：

1. 完整 logit 逆校准 + joint pair 精确预算让 Emptiness 正面过多。
2. 完全移除 side/type 全曲预算后，v17-2000 exposure collapse 为 `100%` 正面。
3. `0.5` 校准 + 旧硬 pair budget 虽使全曲三面总比例接近合理范围，但局部变成分块消费配额：正侧同刻结合接近 0、纯侧段更长、PAD/MULTI 快速侧流严重；pair mask 还会覆盖 joint hint，导致 MIXER 同侧多押重新出现。

因此，v17 teacher-forcing 指标有效，但当前自由解码预算机制仍不成立。v17 尚未晋升，v15 strong 仍是人工比较基线。

## 刚写入但未验证

用户叫停前，`src/dyffusion/sparse_decode.py` 刚改为：

- onset layout 按当前时间进度最小化累计三面配额误差，避免末尾补债式纯侧段。
- joint onset side hint 优先于旧 pair hard mask。
- pair budget 对 type 只保留软影响，MIXER side hint 不再被覆盖。

这次修改尚未运行 `compileall`、测试或自由生成。下次必须先验证代码，再用 v17-5000 生成 Emptiness、Alb、Angel's Salad 三张小探针；不得直接继续长训或更新试玩目录。

## 下次顺序

1. 运行 `python -m compileall -q src scripts` 与 `pytest -q tests`。
2. 用 v17-5000 重跑三张小探针并运行 Region pattern audit。
3. 只有正侧结合、纯侧、MIXER 多押和 PAD/MULTI 快速侧流同时改善，才考虑恢复训练或制作人工试玩包。
4. planner 采空音后续优先做重叠窗概率集成与可学习 anchor correction；不再只增加旧模型步数。
