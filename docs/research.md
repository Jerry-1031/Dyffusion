> 历史文档，记录截至 Phase 14。下文的接手说明、文件路径和待办事项均为当时的记录。最后一轮实验见 [Phase 15](../outputs/training/phase15_v20_geometry_interactions/)。

# Dynamix / Dynamite AI 写谱工具：Dyffusion

> 状态：Phase 14 已确认 v17/v18 的中心位置塌缩主要来自生成时误用 deterministic geometry argmax；恢复 v16 的 `position_temperature=0.25`、`width_temperature=1.0`、`geometry_top_p=0.95` 后位置分布恢复。v16 仍是当前人工视觉基线，v18 sampled geometry 是待复核候选。当前无训练或生成进程运行。  
> 最后更新：2026-08-10

## 0. 接手说明

本文件是项目后续工作的唯一接手起点，不需要读取此前对话。按以下顺序接手：

1. 不要重新下载数据。当前数据位于 `F:\dym`，仅包含 Dynamite 自制谱；未来预计另建 `F:\dyn`，存放 Dynamix 官方谱面与信息列表。
2. `F:\dym\set_raw` 是所有可正式游玩的自制谱，是本轮数据清洗和训练的数据源。`F:\dym\set_test` 是切谱与私下测试上传，不进入当前清洗、统计或训练范围，也不是机器学习意义上的测试集。
3. `F:\dym\list.xlsx` 是歌曲与谱面元数据列表。必须先将表中 `_id/chart.cid` 与本地目录、音频和 XML 对齐；当前快照存在表中有记录但目录缺失、目录存在但表中无记录的情况。
4. 首次只读 inventory 和物量统计已完成，产物位于 `outputs/inventory/`，生成脚本位于 `work/data_inventory/build_inventory.py`。
5. 训练数据 v1 已冻结在 `D:\Dyffusion\processed\v1`：4040 张规范事件谱，按歌曲目录分为 train/validation/test；其中 4032 张进入节奏规划数据集。
6. 整数毫秒数据 v2 已生成在 `D:\Dyffusion\processed\v2_ms`：全部 4040 张谱、5,156,237 个语义事件通过 validator，错误 0；训练主线从这里读取。
7. 12.2M 参数 Conformer 的固定 BPM 逐 tick 与粗格 + offset 实验均已完成，保留为 v1 对照。由于 Dynamite 游戏谱不支持 tempo map，变速歌曲的固定 BPM tick 不具有稳定的局部音乐拍义，Phase 3 改用绝对毫秒时间轴。
8. absolute-time planner 已完成 A（ms-only）与 B（稳定曲 exact base clock、候选曲 masked）各 2000 step；选定 `D:\Dyffusion\runs\rhythm_absolute_ms_b\checkpoint_0002000.pt`。
9. 稀疏 decoder v1-v3 已完成，当前基线为 `D:\Dyffusion\runs\sparse_decoder_v2\checkpoint_0001000.pt`；汇总见 `outputs/training/phase3_results.md`。
10. Phase 4 已完成全曲生成与预算条件 v4 消融。全曲工具为 `scripts/generate_full_song.py`，结果见 `outputs/training/phase4_results.md`；v4 未改善自由运行，v2 继续作为主模型。
11. Phase 5 已完成全曲 count 校准、难度/时长先验和连续位置 v6 消融。自动物量 test WMAPE 从 22.77% 降到 15.97%；v6 自由运行退化，未替换 v2。详见 `outputs/training/phase5_results.md`。
12. Phase 6 已完成 coarse+residual v7、当前 side/type 条件几何 v8、多候选采样基础设施和四首配对全曲评估。v7 与直接采样均为负；v8 test width MAE 改善但全曲位置收益仅边际，v2 继续作为默认。详见 `outputs/training/phase6_results.md`。
13. Phase 7 已完成可选同曲参考 v9 与 planner anchor 放宽消融；两者均未形成有效收益，报告为 `outputs/training/phase7_results.md`。
14. Phase 8 已完成全等级条件 v10-v12、精选风格集、风格特征和 v2/v11 匿名全曲基线。v12 checkpoint 为 `D:\Dyffusion\runs\sparse_decoder_v12_direct_controls\checkpoint_0000500.pt`，报告为 `outputs/training/phase8_results.md`。
15. Phase 9 发现旧全曲默认几何解码严重坍缩：位置几乎全部落在中心 2.0、宽度全部为 1.0、同面连续重复率约 78%。旧 v2/v11 盲测包已删除。v13 使用正确几何范围与 checkpoint class remap，checkpoint 为 `D:\Dyffusion\runs\sparse_decoder_v13_correct_geometry_range\checkpoint_0000500.pt`。
16. Phase 10 已完成 v14-v16：v14 学习 5 ms chord size，v15 再学习每个 onset 的三面组成，v16 压缩 chord 类别但人工观感退化。当前以 v15-2000 为候选，v16 仅保留消融；详见第 8.5 节。
17. Phase 11/12 已确认 strong 位置/类型重复惩罚优于 medium，并完成 4032 张训练谱的 Region 条件布局审计。v17 改为 onset-group 联合三面布局，MIXER 同侧同刻最多 1 个事件，并校正 planner 加权 BCE 概率；详见第 8.6 节。
18. Phase 13 将联合三面布局从自由自回归历史中解耦，新增 audio-aligned layout head、左右镜像等价解码、validation Region 组合校准和保守 multiplicity 校准。当前 checkpoint 为 `D:\Dyffusion\runs\sparse_decoder_v18_audio_onset_layout\checkpoint_0001000.pt`，三张候选在 `outputs/training/phase13_v18_final_probe/`；详见第 8.7 节。
19. Phase 14 复核发现 v16 与 v17/v18 探针使用了不同 geometry decode：v16 使用 `position_temperature=0.25`、`width_temperature=1.0`、`geometry_top_p=0.95`，v17/v18 探针误用了 0 温度。现已将这组参数设为 `generate_full_song.py` 默认；同一 v18 checkpoint 的位置标准差从约 `0.12` 恢复到 `1.07`，无需重训即可验证。针对 v16 纵连，默认位置惩罚同步设为 `position_repeat_penalty=0.3`、`chord_position_penalty=0.6`；同 checkpoint A/B 将 exact repeat 从 `33.7%` 降至 `9.5%`，同位置 chord pair 保持 `2.8%`。

### 当前本地入口

- 项目交接文档：本文件。
- Dynamite 自制谱数据：`F:\dym\set_raw`、`F:\dym\set_test`、`F:\dym\list.xlsx`。
- Dynamix 官方谱数据：尚未取得；未来预计放在 `F:\dyn`，不得与 `dym` 混为同一数据来源。
- 已克隆参考仓库：工作区根目录下的 `work\repo-research\`。
- 用户可见研究输出：工作区根目录下的 `outputs\`。
- 冻结训练数据：v1 基线为 `D:\Dyffusion\processed\v1`；当前主数据为 `D:\Dyffusion\processed\v2_ms`。
- 音频特征缓存：`D:\Dyffusion\features\`。
- 训练环境与 checkpoint：`D:\Dyffusion\venv`、`D:\Dyffusion\runs\`。
- 当前训练结果：`outputs/training/phase3_results.md` 至 `phase8_results.md` 与同目录 JSON；全曲生成脚本为 `scripts/generate_full_song.py`，窗口诊断脚本为 `scripts/generate_sparse.py`。

### 数据取得状态

- 远端暴露的完整 Dynamite 自制谱数据已同步；`dym` 下有 `set_raw`、`set_test` 和本地的 `list.xlsx`。
- 远端总计 21000 个目录项、16.46 GB。
- 本地普通文件共 16990 个：`set_raw` 14313 个，`set_test` 2677 个。
- 最终普通 rsync、逐文件 checksum rsync 和 dry-run delete comparison 均无差异；本地副本与远端当时暴露内容一致。
- 16990 是普通文件数，不是谱面数；历史上“约 2000 张谱面”的估计与当前元数据、目录规模不符，不再作为项目规模依据。
- 2026-07-17 首次只读核对：`list.xlsx` 有 4858 条歌曲记录和 5812 个 `chart` 条目；本地有 3339 个 `set_raw` 目录。当前统计与训练工作只处理 `set_raw`，详细差异见第 2.4 节。

## 1. 项目目标

开发一个面向 Dynamix / Dynamite 三面下落式谱面的 AI 辅助写谱工具。工具接收音乐、XML 导出所需的 base BPM 和目标难度等条件，生成可导入 Dynamix 的 XML 谱面。

首版定位是“生成候选谱并辅助人工修改”，而不是声称一次生成即可达到正式 Ranked 质量。Ranked 模式表示以高质量、稳定和可玩性为生成目标，不构成质量保证。

### 必选输入

- 音频。
- XML 导出使用的单个 base BPM。
- 谱面类型：`Ranked` 或 `Unranked`。
- 分类难度：`CASUAL`、`NORMAL`、`HARD`、`MEGA`、`GIGA`、`TERA`。
- 数值等级：Ranked 通常为 1-15 的小数；Unranked 通常为 1-17，也允许范围外整数。

### 可选输入

- 同曲参考谱：osu!mania 谱面或同曲其他 Dynamix 难度。
- 目标游戏 note 数。
- 正面与侧面 note 比例。
- Tap、Hold、Chain 比例。

### 暂不作为模型条件

- 谱师身份或谱师字符串。

Dynamite 社区存在马甲、合作名义和谱师样本严重不均衡的问题。手动合并身份成本高、标签仍有噪声，并且少样本谱师无法形成稳定风格表示。因此首版不统计谱师身份，也不训练谱师 embedding。

XML 中的谱师字段仅作为普通输出元数据，由用户填写或使用明确的 AI 生成标识。未来若需要风格控制，应从一张或多张参考谱提取匿名 style embedding，而不是依赖谱师名字。

## 2. 已知数据条件

- 已获得服务器当时暴露的 Dynamite 自制谱完整数据副本，位于 `F:\dym`，共 16.46 GB、16990 个普通文件。
- `set_raw` 为正式可游玩谱，是当前清洗、统计和训练对象；`set_test` 为切谱与私下测试上传，当前不处理。
- 当前没有 Dynamix 官方谱数据。未来取得后放入独立的 `F:\dyn`，保留官方谱与自制谱的来源标签，再决定是否联合训练。
- `set_raw` 中缺少 `list.xlsx` 难度元数据的 180 张 XML 主要是重复谱，少数是无训练价值的 4K 高难转谱；首轮及后续正式训练均直接排除，不尝试补难度标签。
- `list.xlsx` 每行对应一首歌曲，可关联一份全曲音频、一份预览、一张背景图以及一个或多个难度 XML。
- 每个 chart 可关联：三面 note XML、Ranked/Unranked、整数等级、分类难度和可选精确等级；歌曲行还包含曲名、曲师和谱师等元数据。
- 学校计算集群可提供充足训练算力。
- 批量读取权限和传输已经解决；训练数据授权边界、音频使用范围、元数据完整度和后续发布权限仍需确认。

算力充足不能替代数据多样性。当前表中共有 4858 首歌曲、5812 个 chart 条目，但真正可用于训练的范围必须以 `set_raw`、元数据对齐结果和清洗结果为准，不能直接使用整张表的行数或 chart 数。若一首歌有多个难度，独立音频数量也会少于谱面数量。

### 2.1 `dym` 目录语义

| 路径 | 业务含义 | 是否进入训练 |
|---|---|---|
| `F:\dym\set_raw` | 所有可正式游玩的 Dynamite 自制谱 | 是，完成清洗和歌曲级切分后使用 |
| `F:\dym\set_test` | 切谱；以及自制过程中为服务器测试而私下上传的谱 | 否，当前不清洗、不统计、不训练 |
| `F:\dym\list.xlsx` | 歌曲、chart、Ranked 状态、难度和谱师等元数据 | 用于关联和条件标签，必须先与文件对账 |
| `F:\dyn` | 未来的 Dynamix 官方谱与信息列表 | 尚不存在，后续独立接入 |

这里的 `set_test` 是业务数据类型，不是模型的 test split。模型的 train/validation/test 必须从清洗后的 `set_raw` 按歌曲目录重新划分。

### 2.2 `list.xlsx` 结构

工作表名为 `Set`，第一行为标题，共 9 列：

| 列名 | 含义 |
|---|---|
| `_id` | 歌曲 ID，同时是歌曲文件夹名和本地资源文件名前缀 |
| `chart` | JSON 数组；每项描述一个难度谱面的 `cid`、分类难度、整数等级和精确等级 |
| `composerName` | 曲师 |
| `info` | JSON 对象；包括 `shortId`、`isTest`、游玩次数、封面镜像 URL、介绍和提交时间 |
| `isRanked` | 当前歌曲/谱面组的 Ranked 状态 |
| `misc` | 其他信息，可能为空 |
| `musicTitle` | 曲名 |
| `noterId` | 谱师 ID 列表或相关结构 |
| `noterName` | 谱师显示名 |

`chart` 和 `info` 使用 MongoDB Extended JSON 风格。数值可能是普通 JSON number，也可能包装为 `{"$numberInt":"..."}`、`{"$numberDouble":"..."}` 等形式；数据解析器必须统一解包，不能假设 `rValue` 永远是普通浮点数。

`chart` 项字段：

- `cid`：谱面 ID，对应 `<cid>.xml`。
- `difficultyClass.$numberInt`：分类难度编号。
- `difficultyValue.$numberInt`：整数等级。
- `rValue`：精确等级；通常只有 Ranked 数据可能大于 0，但 Ranked 数据也允许为 0。

难度编号映射：

| 编号 | 难度 |
|---:|---|
| 1 | CASUAL |
| 2 | NORMAL |
| 3 | HARD |
| 4 | MEGA |
| 5 | GIGA |
| 6 | TERA |

Galerie 示例位于 Excel 第 11 行：

| 字段 | 值 |
|---|---|
| `_id` | `5c98c5de80c71f6bd1c2b015` |
| `musicTitle` | `Speicher Galerie` |
| `composerName` | `Triodust` |
| `isRanked` | `true` |
| `noterName` | `RipHall` |
| `info.shortId` | `s110` |
| `info.isTest` | `false` |

该行的两个 chart：

| `cid` | 分类难度 | 整数等级 | `rValue` |
|---|---|---:|---:|
| `5c98c5de80c71f6bd1c2b012` | NORMAL (`2`) | 6 | 0 |
| `5c98c5de80c71f6bd1c2b014` | MEGA (`4`) | 11 | 11.3 |

### 2.3 歌曲目录与命名规范

正常情况下，每个歌曲目录以 `_id` 命名，并包含一份全曲音频、一份预览音频、一张背景图，以及 `chart` 数组中列出的若干 XML：

```text
<_id>/
  <_id>m.mp3 或 <_id>m.wav   # 全曲音乐
  <_id>p.mp3 或 <_id>p.wav   # 预览，不用于训练
  <_id>c.<图片扩展名>         # 背景图
  <cid>.xml                  # 一个难度的谱面
```

Galerie 的实际目录 `F:\dym\set_raw\5c98c5de80c71f6bd1c2b015` 已核对，包含：

- `5c98c5de80c71f6bd1c2b015m.mp3`
- `5c98c5de80c71f6bd1c2b015p.mp3`
- `5c98c5de80c71f6bd1c2b015c.jpg`
- `5c98c5de80c71f6bd1c2b012.xml`
- `5c98c5de80c71f6bd1c2b014.xml`

### 2.4 2026-07-17 只读核对结果

本轮对 `list.xlsx` 与本地目录进行了全量只读交叉核对：

- Excel 有 4858 条歌曲记录，`_id` 全部非空且无重复；共 5812 个 chart 条目。
- `set_raw` 有 3339 个歌曲目录；其中 3185 个能匹配 Excel 行，对应 4124 个 chart 条目，另有 154 个目录不在 Excel 中。
- Excel 中有 1 条 `info.isTest=false` 的正式谱记录在 `set_raw` 中找不到目录。因此 `list.xlsx` 不能直接当作本地训练文件清单。
- 对所有“Excel 行与目录成功匹配”的歌曲，`chart.cid` 与 XML 文件名完全一致：未发现缺失 XML 或额外 XML。
- 正常资源命名规则有 3 个明确例外：`iLLness LiLin` (`5ce93ccdb9ced61d13367add`) 缺预览；`Revival of Kalpa` (`5fb6f1bd2496ed90dd82446e`) 只剩 XML，缺音乐、预览和背景图；`嬢王` (`668f4cb9cf41b443ea4688c6`) 的预览后缀为 `.mp3old`，不能按正常预览音频读取。
- 表中有 1 个 `isRanked=false` 但 `rValue>0` 的 chart：`Alea jacta est!`，CID `60981ae0d83a486d824937d5`，GIGA 15，`rValue=11.3`。这是需要清洗或人工确认的脏数据例外。另有 140 个 Ranked chart 的 `rValue=0`，符合“Ranked 也可能没有精确等级”的规则。
- 唯一一条 `info.isTest=false` 但 `set_raw` 无目录的 Excel 记录是 `1949` (`_id=5db942b96160d82dc0c4a41b`)，包含 CID `5db942b96160d82dc0c4a415` 和 `5db942b96160d82dc0c4a416`。
- `set_raw` 实际有 4304 个 XML：4278 张可计算物量；16 个是 0 字节空文件，10 个内容是服务器错误 JSON 而非 XML，因此这 26 个不能作为谱面读取。
- 另有 19 张可统计但需保留警告：2 张正文为 UTF-8、XML 声明却写成 UTF-16，已在只读统计时修正声明；其余 17 张存在 HOLD/SUB 数量、链接或面内 ID 异常。HOLD/SUB 异常不从物量统计中删除，仍按每个 HOLD 两个 note 计数。
- 上述 26 张错误文件和 19 张警告谱面的曲名、CID、错误类型及完整路径见 [`outputs/inventory/anomalies.md`](outputs/inventory/anomalies.md)。
- 154 个无 Excel 歌曲行的目录中，有 152 个目录包含 180 张 XML；这些谱已确认大多是重复谱，少数是无训练价值的 4K 高难转谱。训练时全部忽略，名单见 [`outputs/inventory/missing_metadata_songs.csv`](outputs/inventory/missing_metadata_songs.csv)。
- 表中实际出现了全部六种分类难度，包括 290 个 TERA (`6`) chart。

因此，inventory 必须分别报告“Excel 元数据记录”“本地歌曲目录”“成功对齐的 chart”和“最终可训练样本”，不能把其中任一数量直接称为训练集规模。

### 2.5 冻结训练数据 v1

`work/training_manifest/build_training_dataset.py` 对 4304 张 `set_raw` XML 做了只读转换，源目录 `F:\dym` 未发生修改。派生数据位于 `D:\Dyffusion\processed\v1`：

- 4040 张 chart、3117 首歌曲通过规范事件准入；264 张 chart 被排除。
- chart split 为 train 3797、validation 124、test 119；歌曲组为 2929、94、94，约为 `94/3/3`。
- 同一歌曲目录下的不同难度强制在同一 split。不同歌曲目录不因曲名、谱师或音频相同而合并，按独立音乐处理。
- 音频只计算 SHA-256 作完整性和重复审计，不做感知指纹聚类。审计发现 102 组完全相同音频，其中 13 组跨 split；按项目决策保留现状，不用于训练样本合并或 split 干预。
- 4040 份 gzip JSON 事件文件通过独立 validator：CID 唯一、同曲不跨 split、无 XML note ID 泄漏、Hold 只保存 duration、Region/type 合法，验证错误为 0。
- 规范事件 XML serializer 已完成全量语义往返：4040/4040 重新生成并由清洗阶段同一个 parser 重读通过，失败 0。报告位于 `D:\Dyffusion\processed\v1\roundtrip_report.json`，派生 XML 位于同目录 `roundtrip_xml`。
- 规范时间对齐公式为 `audio_seconds = (m_time - m_timeOffset) * 240 / BPM`。事件粗量化到 `1/48 beat`，同时保存 `tick_residual_48`；Hold 时长也保存 tick 与 residual。

264 张排除谱的原因可重叠：无 Excel 元数据 180、无效 XML 内容 26、NaN/Infinity 数值 23、HOLD/SUB 结构错误 21、Region/note 类型冲突 16、Region 缺失或拼写错误 7、缺全曲音频 1、面内重复 note ID 1。每张具体谱的 CID、曲名、路径和原因见 `D:\Dyffusion\processed\v1\excluded_charts.csv`，汇总见同目录 `dataset_summary.json`。

节奏规划层进一步排除 3 张空谱和 5 张音频范围覆盖不足的谱，最终 `rhythm_manifest.csv` 有 4032 张。2997 份唯一音频已缓存为 16 kHz、80 Mel、64 ms window、10 ms hop 的 float16 特征，约 6.6 GB；8 份坏帧 MP3 经 FFmpeg 回退解码后全部成功。

### 2.6 整数毫秒训练数据 v2

用户已人工确认全部 `set_raw` 谱面的 XML 到音频时间公式无例外：

```text
BPM = m_barPerMin * 4
time_ms = round_half_up((m_time - m_timeOffset) * 240000 / BPM)
duration_ms = round_half_up(duration_raw * 240000 / BPM)
```

游戏中的 Dynamite 谱面不支持同曲多 BPM。变速歌曲仍用一个 base BPM 写整张 XML，因此 `m_time` 在变速段只是固定 base BPM 坐标，不能从中可靠恢复真实 tempo map，也不应继续将 `1/48 beat` 当作训练主时间轴。v2 统一改用从上述公式得到的绝对音频时间：

- 输出目录：`D:\Dyffusion\processed\v2_ms`；生成脚本为 `work/training_manifest/build_millisecond_dataset.py`，validator 为同目录下的 `validate_millisecond_dataset.py`。
- 普通事件保存整数 `time_ms`；Hold 另存整数 `duration_ms`。精确到 1 ms，舍入规则固定为十进制 `ROUND_HALF_UP`，不使用 Python 的 ties-to-even `round()`。
- 原谱事件同时保留 `source_time_raw`，Hold 保留 `source_duration_raw`，供原始数据无损 XML 回写与审计；新生成事件不需要这些源字段。
- 新生成事件导出 XML 时，使用 `m_time = time_ms / 1000 * base_BPM / 240 + m_timeOffset`；Hold 时长使用 `duration_raw = duration_ms / 1000 * base_BPM / 240`。
- v2 共含 4040 张 chart、4032 张 rhythm chart、5,156,237 个事件。最大舍入误差为 0.5 ms，负时间事件 0；2091 个不同原始时刻在同面取整到同一毫秒，约占事件总数 0.04%，事件表示本身允许同刻多 note。
- validator 检查整数类型、公式、时间单调性、Hold 时长、Region/type 与旧 tick 字段残留，当前错误为 0。汇总见 `dataset_summary.json`，验证见 `validation_report.json`。

用户给出的核验例：`m_barPerMin=41.25`，所以 `BPM=165`；`m_timeOffset=-0.125`、`m_time=0.25` 时，绝对时间为 `545.4545... ms`，存为 `time_ms=545`。由 545 ms 反算得到 `m_time=0.2496875`，这是 1 ms 量化后的预期结果。

### 2.7 XML + 音频局部 tempo 原型

为弥补纯毫秒表示缺少显式节拍关系的问题，已在 `work/tempo_map_inference/` 实现局部 tempo sidecar 原型。它以 XML onset 与音频 onset 强度分别计算候选 BPM 似然，再通过连续性约束的 Viterbi 合并；osu! timing points 只在推断完成后用于盲测，不进入推断输入。

首个样例 `steganography` 含 28 个真实 timing point。考虑 BPM 半/倍频对训练节奏关系影响较小，辅助 tempo 反复乘/除 2 后统一到 `[120, 240)`；原始推断 BPM 仅保留审计。结果如下：

- fused XML+audio 的规范 BPM 中位误差为 1.5 BPM，73.1% 的谱面活动时间落在真实规范 BPM 的 `+/-5%`；audio-only 为 71.7%，XML-only 为 63.0%。
- fused 原始 BPM 中位误差为 3 BPM，能恢复主要稳定段和相当部分连续变速，但仍存在半/倍频选择及短暂伪变速段。
- 推断拍相位尚不可靠：消除两份音源的常量偏移后，规范 beat grid 的 `+/-35 ms F1` 仅为 0.379。

因此当前只批准将 `canonical_bpm_120_240 + confidence` 作为可丢弃、带置信度 mask 的软辅助特征或辅助 loss。禁止用该原型硬吸附 note、覆盖 `time_ms`、重写 XML 或作为硬 beat-phase 标签。完整说明、sidecar、报告和曲线图见 `work/tempo_map_inference/README.md` 与其 `output/steganography/` 子目录。

对全部 4032 张 rhythm chart（3111 首歌曲）的 `1/48 beat` 残差审计进一步确认，变速/弥散网格是少数。统计先消除整谱固定网格相位，再用 1-12 阶圆周谐波排除稳定的 1/96、1/144 等细网格：

- 84.2% 的歌曲没有任何独立时刻超过 0.1 tick 残差；89.2% 的歌曲偏格比例不超过 1%，92.9% 不超过 5%。
- “明显偏格”上界为 219/3111 首（7.04%）；“强偏格”上界为 145/3111 首（4.66%）。
- 排除稳定细分网格后的平衡估计为 113/3111 首（3.63%）、137/4032 张 chart（3.40%）属于高可信变速/弥散网格候选。谐波阈值敏感范围为歌曲的 2.28%-4.08%。
- `steganography` 有 75.2% 的独立时刻在相位校正后仍超过 0.1 tick，最佳 1-12 阶谐波集中度仅 0.259，明确落入候选。

因此后续不需要为约 93% 的稳定歌曲强制推断复杂 tempo map：稳定曲优先使用 base BPM 节奏条件；约 3%-4% 的候选曲使用毫秒主轴并可选接入带置信度的局部 tempo sidecar。完整报告及候选名单位于 `work/tempo_map_inference/output/offgrid_audit/`。

## 3. Dynamix 谱面格式

研究样本：`_map_Redshift_G.xml`，位于 `work\_map_Redshift_G.xml`。

### 3.1 XML 结构

- 根节点：`CMap`。
- 正面：`m_notes/m_notes/CMapNoteAsset`。
- 左面：`m_notesLeft/m_notes/CMapNoteAsset`。
- 右面：`m_notesRight/m_notes/CMapNoteAsset`。
- 每个 note 资产包含：
  - `m_id`
  - `m_type`
  - `m_time`
  - `m_position`
  - `m_width`
  - `m_subId`
- 根节点还包含 `m_timeOffset`、`m_barPerMin`、区域类型、地图 ID 和路径等字段。

Ranked/Unranked、分类难度、整数等级、精确等级和谱师等外部元数据来自 `list.xlsx`，不应要求 XML 自身包含这些字段。

### 3.2 侧面区域类型

左面和右面各自有独立的下落区域类型，保存在 XML 根节点：

```xml
<m_leftRegion>PAD</m_leftRegion>
<m_rightRegion>PAD</m_rightRegion>
```

合法类型与允许的 note 类型：

| Region | 允许的 note |
|---|---|
| `PAD` | Tap (`NORMAL`)；Hold (`HOLD + SUB`) |
| `MIXER` | Chain (`CHAIN`) |
| `MULTI` | Tap、Hold、Chain 均允许 |

这些约束分别作用于左面和右面。parser 必须读取 `m_leftRegion/m_rightRegion`，validator 必须检查各侧 note 类型与 Region 是否兼容，serializer 必须原样写回。模型训练和推理时应将左右 Region 作为谱面级条件；约束解码器在输出侧面事件时必须屏蔽对应 Region 不允许的类型。

### 3.3 Note 类型

模型层使用三种语义类型：

- Tap：XML 中为 `NORMAL`。
- Hold：XML 中为 `HOLD`，通过 `m_subId` 指向同面的 `SUB` 终点。
- Chain：XML 中为 `CHAIN`。

`SUB` 不是独立可玩类型，而是 Hold 的终点资产。模型内部应将 Hold 表示为“起点 + 时长”，导出 XML 时再展开为一对 `HOLD + SUB`。

### 3.4 零时长 Hold

Hold 时长允许为 0。零时长 Hold 在写谱中有特殊功能，虽然行为类似 Tap，但在游戏 note 计数中占两个 note。它必须作为独立合法现象保留，禁止在清洗、训练或后处理中改成 Tap。

模型不应预先硬编码零时长 Hold 的使用规则，应从足够数据中学习其音乐、难度和布局语境。

### 3.5 时间与几何范围

- 训练与生成的规范时间使用整数绝对毫秒：`time_ms`；Hold 时长使用 `duration_ms`，均精确到 1 ms 并按 `ROUND_HALF_UP` 取整。
- `m_barPerMin/m_timeOffset/m_time` 只用于 XML 与绝对毫秒之间的确定性转换；`BPM = m_barPerMin * 4`。
- `pos` 合法范围为 `[-1, 6]`，常用范围约为 `(0, 5)`。
- `wid` 合法范围为 `[0.1, 8.0]`，常用范围约为 `(0.5, 2)`。
- 首版模型可将 `pos` 和 `wid` 量化到 0.1。

0.1 是模型和导出策略，不是原始 XML 的固有精度。样本中存在 `1.425`、`0.75` 等未落在 0.1 网格上的值。如果后续发现 0.1 影响表现，可增加类似 Mapperatorinator V32 的粗粒度 + 精细偏移 Token，而不改变整体架构。

变速音乐不要求恢复 tempo map：服务器实机谱只保存固定 base BPM 坐标，现有 `m_time` 无法唯一推出所有真实变速点。模型直接在绝对音频时间上学习；base BPM 仅在 XML 导入/导出边界使用。

### 3.6 样本统计核验

该 XML 样本包含：

| 项目 | 数量 |
|---|---:|
| 正面资产 | 850 |
| 左面资产 | 34 |
| 右面资产 | 31 |
| XML 总资产 | 915 |
| Tap / NORMAL | 186 |
| Hold 起点 | 301 |
| Chain | 127 |
| SUB | 301 |
| 语义可玩事件 | 614 |
| 零时长 Hold | 34 |

其他核验结果：

- ID 从 0 到 914，在三面之间全局连续且无缺号。
- 301 个 Hold 均正确链接到同面的 SUB。
- 样本实际 `pos` 范围为 `[-0.5, 4.7]`。
- 样本实际 `wid` 范围为 `[0.75, 6.15]`。

上述 ID 连续性仅是该样本的事实，不是全数据规则。全量 `set_raw` 中大量历史谱面会在不同面复用 `m_id`，parser 不得强制要求跨三面全局唯一或连续；HOLD 只需按实际格式检查同面 SUB 关系，并允许愚人节谱等已知特殊数据以警告状态保留。

### 3.7 Note 数口径

项目中必须同时区分两种计数：

```text
semantic_event_count = tap + chain + hold
game_note_count      = tap + chain + 2 * hold
```

目标 note 数默认指 `game_note_count`。Tap/Hold/Chain 比例则默认按语义事件起点计算。零时长 Hold 也按两个游戏 note 计数。

## 4. 推荐中间表示

模型不应直接生成 XML 字符串。先生成结构化事件，再通过确定性 serializer 导出 XML：

```text
{
  time_ms,
  side,
  type,
  pos10,
  wid10,
  duration_ms?
}
```

建议取值：

- `time_ms`：单调非递减的绝对音频时间，1 ms 整数。
- `side`：`front | left | right`。
- `type`：`tap | hold | chain`。
- `pos10`：`[-10, 60]`，导出时除以 10。
- `wid10`：`[1, 80]`，导出时除以 10。
- `duration_ms`：仅 Hold 使用，1 ms 整数，允许为 0。

事件序列之外，每张谱还必须保留以下谱面级上下文：

```text
{
  left_region:  PAD | MIXER | MULTI,
  right_region: PAD | MIXER | MULTI
}
```

Region 不能从侧面已有 note 类型反推，因为空侧面仍需要合法的导出值。模型输入、训练 manifest、validator 和 serializer 都必须显式保存它。

同一毫秒可以出现多个事件。事件表示必须允许同面、同刻、不同位置或宽度的多个 note，不能使用“每面每帧最多一个事件”的固定通道假设。

## 5. 推荐系统架构

```mermaid
flowchart LR
    A["音频"] --> B["5 ms Mel/MERT特征<br/>固定真实时间"]
    B --> C["共享音乐编码器"]
    C --> H["采音/密度辅助头"]
    C --> D["稀疏事件解码器"]
    H --> D

    R["可选参考谱<br/>osu!mania/同曲其他难度"] --> E["跨格式参考谱编码器"]
    E --> D

    M["类型/分类难度/等级<br/>数量与比例"] --> D
    D --> F["预算式约束解码"]
    F --> V["合法性验证"]
    V --> Q["难度估计<br/>质量与创新评分"]
    Q --> X["Dynamix XML序列化"]
```

### 5.1 软两阶段设计

采音/密度头是辅助任务，不是硬性瓶颈。稀疏事件解码器同时读取音乐编码和采音预测；即使辅助头漏掉某个特殊配置，解码器仍可根据音乐直接生成事件，避免传统硬两阶段模型的误差传播。

### 5.2 音乐编码

- 当前主线使用固定真实时间的 Mel 频谱，不依赖 tempo map。
- MERT 或其他预训练音乐编码器作为后续消融实验，不应成为第一版的前置依赖。
- 规范事件时间为 1 ms 整数；音频前端使用 5 ms hop，planner 每 20 ms 输出一个粗格，再用 4-way 5 ms offset 定位。每个粗格输入按时间顺序拼接四帧 80 Mel 为 320 维，不做平均，以保留格内 offset 信息。最终稀疏事件另预测 1 ms residual，不恢复固定 BPM 的 `1/48 beat` 网格。

为兼顾毫秒表示的普适性和稳定速度歌曲的节奏关系，planner 使用“绝对时间为权威、节拍相位为可屏蔽辅助”的双时钟。对不在高可信变速/弥散候选名单中的歌曲，按 XML 的精确 base BPM 计算：

```text
m_time(t)  = time_ms * base_BPM / 240000 + m_timeOffset
bar_phase  = frac(m_time(t))
beat_phase = frac(4 * m_time(t))
```

将 `bar_phase/beat_phase` 编成 Fourier 特征，并附带 `rhythm_mode=stable_base`。它们只作为输入条件，事件标签始终是 `time_ms`，不得把 note 吸附回固定 BPM 网格。对审计得到的 113 首高可信候选歌曲，必须按 `song_id` 将标记传播到同曲所有难度：固定 BPM phase 全部置零并关闭 mask，使用 `rhythm_mode=variable_candidate`；这些歌曲先按 ms-only 训练。局部 tempo sidecar 只有在该子集明显落后时才进入后续消融。

2026-07-17 的正式 A/B 已验证该策略：B-2000 的 validation AP/严格 F1 为 `0.7269/0.6867`，A-2000 仅为 `0.0521/0.0966`。B 的 variable candidate 严格/`+/-20 ms` F1 为 `0.1080/0.3202`，没有低于 A 的 `0.1039/0.2111`，因此当前不执行 tempo sidecar 实验 C。

### 5.3 稀疏事件解码

推荐使用类似 Mapperatorinator 的音频编码器 + 自回归事件解码器，而不是 Mug-Diffusion 的固定 4K 稠密网格。解码器按事件输出时间、面、类型、位置、宽度和时长，仅在有 note 时产生 Token。

### 5.4 参考谱编码

osu!mania 参考谱不能直接把 4K/7K 列映射成 Dynamix 三面。应先转换成跨游戏时间轴特征，例如：

- 整数毫秒时间位置。
- Tap/Hold 起点与时值。
- 同刻 note 数和 chord size。
- 局部密度、休止和节奏型。
- 归一化轨道位置。
- 来源游戏和参考谱难度 Token。

训练时优先用“同曲其他 Dynamix 难度”模拟参考谱条件，并随机丢弃参考输入，使模型同时支持有参考和无参考生成。这一机制可借鉴 Mapperatorinator 的 `GD` 上下文。

### 5.5 预算式约束解码

仅将目标 note 数和比例作为条件 Token，通常无法精确满足要求。解码器应维护剩余预算：

- 剩余游戏 note 数。
- 剩余正面/侧面配额。
- 剩余 Tap/Hold/Chain 配额。
- 剩余歌曲时长和局部密度预算。

通过 logit mask、动态 bias 和候选重排保证目标数量与比例。由于 Hold 消耗两个游戏 note，预算更新必须使用游戏 note 口径。

### 5.6 当前预计最优主模型

当前最值得投入的正式模型不是纯扩散、纯帧分类或“采音结果硬传给排谱器”的两段流水线，而是一个带辅助节奏规划与约束解码的稀疏 encoder-decoder Transformer：

1. **Absolute-time 音频前端**：使用 5 ms hop 的固定真实时间 log-Mel；planner 使用 20 ms 粗格 + 4-way 5 ms offset。第一版不恢复 tempo map；正式消融中再比较冻结 MERT 特征和融合特征。
2. **共享音乐编码器**：使用约 30M-80M 总参数规模的 Conformer/Transformer 或 Mapperatorinator/Whisper 风格编码器。数据规模未核实前不训练 200M 以上模型。
3. **软节奏规划头**：从共享编码输出预测每个粗格的事件存在概率、格内 offset、局部密度、预计同刻事件数和粗类型分布。它提供辅助 loss 和 soft conditioning，但不决定最终 note，避免漏采音后无法恢复。
4. **稀疏自回归事件解码器**：按事件语法输出：

   ```text
   <time_delta_ms> <side> <type> <pos10> <wid10> [<duration_ms>]
   ```

   同一毫秒的后续事件使用零 time delta。解码器只在存在 note 时输出，天然支持同面同刻多个不同位置/宽度事件。
5. **条件前缀与动态预算状态**：生成必选输入为 Ranked/Unranked、分类难度、整数等级、左 Region 和右 Region；Ranked 精确小数等级可选并带独立有效 mask。目标游戏 note 数、正侧比和三类型比例属于额外控制。推理时同时提供条件 Token 和“剩余预算”状态。左右 Region 必须在生成前分别确定为 `PAD/MIXER/MULTI`，不能被 dropout 成未知后任意生成。
6. **可选参考谱编码器**：将同曲 Dynamix 或 osu!mania 参考谱编码成统一的绝对毫秒时间轴事件，加入来源游戏/难度 Token，通过 cross-attention 进入事件解码器。训练时随机丢弃参考谱，避免模型依赖参考输入。
7. **硬约束解码器**：强制单调时间、合法 side/type、左右 Region 与侧面 note 类型兼容、`pos/wid` 范围、非负 Hold 时长、游戏 note 预算以及 XML 可序列化性。零时长 Hold 保持合法且消耗两个游戏 note。
8. **多候选重排**：每组输入生成多个候选；Ranked 以合法性、音乐对齐、难度一致性和质量排序为主，Unranked 在硬可玩约束内提高新颖性权重。

推荐训练顺序：

1. 冻结训练 manifest：仅保留 `set_raw` 中元数据完整、XML 可解析、全曲音频存在的谱；排除无元数据、空文件、服务器错误占位、无音频和未确认结构异常。只按歌曲目录分组切分，音频 SHA-256 仅用于审计，不跨目录合并。
2. 实现包含左右 Region 的 parser、规范事件转换、validator 和 serializer，对最终 manifest 做全量往返与合法性测试。
3. 第一轮 GPU 实验已完成固定 BPM 逐 `1/48 beat` 与每拍 12 粗格 + 4-way offset 两种节奏规划，作为 v1 对照保留；变速曲审计后不再将该网格用于主训练。
4. 使用 v2_ms 先做固定真实时间 planner 的 A/B 消融：A 为 ms-only，B 为 ms + 稳定曲精确 base clock、候选曲 masked。B 确认有效后，再将同一时间接口接入不带参考谱的稀疏自回归事件解码器。
5. 只有 variable candidate 子集在 B 中明显落后时，才为候选曲批量生成 soft local tempo sidecar，作为实验 C；禁止覆盖绝对毫秒标签。
6. 加入多条件 dropout、预算式解码和多候选重排；左右 Region 始终作为硬条件保留。
7. 在 Dynamite 单域端到端基线稳定后，再在较大 osu!mania 数据上预训练音乐节奏与跨游戏参考编码，并适配 Dynamix 三面几何。
8. 最后训练难度估计器、Ranked 质量排序器和新颖性评分器；这些评分器不阻塞首个生成基线。

这是“预计最优”而不是未经实验的最终定论。必须保留以下消融：有/无节奏规划头、Mel/MERT/融合、从零训练/预训练、普通条件采样/预算式约束、有/无参考谱、不同模型规模。

### 5.7 当前方案的实现难度

该中等规模、低架构风险改造现已完成，旧训练系统未被推翻：

- 已新增独立 `AbsoluteTimeRhythmWindowDataset`，从 v2 `time_ms` 读取固定 8 秒窗口，生成 20 ms coarse bin 与 4-way 5 ms offset；旧 `RhythmWindowDataset` 保留用于 v1 复现。
- 可直接复用现有 5 ms Mel 缓存、Conformer 主体、presence/count/side/type/fine-offset heads、loss、checkpoint 管理和大部分训练循环。
- phase Fourier 特征与有效 mask 已通过独立投影接入；variable candidate 在数据层按 `song_id` 显式屏蔽，零向量不会被误解为真实相位。
- 训练和评估脚本已改为毫秒容差并保留旧配置兼容；当前自动测试 12 项通过。

最容易出错的边界是：窗口首尾事件归属、同一毫秒多个事件、5 ms offset 的取整、音频尾部 valid mask、稳定/候选歌曲标记泄漏，以及 validation/test 仍误用 tick 指标。absolute-time Dataset 在开训前必须对这些情况做单元测试，并抽样与 v2 事件文件逐项核对。

## 6. Ranked 与 Unranked

Ranked/Unranked 既是训练条件，也是不同的推理与候选选择策略，不能只依靠一个标签或简单调高温度。

### Ranked 模式

- 严格执行格式、范围、连接和可玩性规则。
- 使用较低随机度。
- 生成多个候选，以质量评分和目标难度一致性优先重排。
- 对超范围位置、异常重叠、失控密度等实行硬约束。

### Unranked 模式

- 仍保留 XML 合法性和基本可玩性硬约束。
- 提高新颖性、多样性和非典型结构的评分权重。
- 允许更宽的等级和布局分布。
- 不应把 Unranked 简单理解为低质量输出。

建议分别训练或组合以下评分器：

- XML/规则合法性验证器。
- 音乐对齐与采音评分器。
- Dynamix 难度估计器。
- Ranked 质量分类器或排序器。
- 新颖性评分器，例如与训练集最近邻谱面的距离。
- 最终的人工谱师成对偏好评分。

## 7. 参考项目结论

### 7.1 Mapperatorinator：主代码参考

项目：[OliBomby/Mapperatorinator](https://github.com/OliBomby/Mapperatorinator)  
核验状态：2026-07-12 仍有提交，当前配置使用现代 PyTorch、Flash Attention 和稀疏事件生成。

重点迁移：

- 固定事件词表、`EventType`、`EventRange` 和 Tokenizer 分层。
- 音频编码器 + 稀疏自回归事件解码器。
- 难度、比例、描述等前缀条件 Token。
- 条件 dropout、未知条件 Token 和 classifier-free guidance。
- `GD` 同曲其他难度上下文：训练时从同一 mapset 随机抽另一张谱作为输入。
- 长曲分窗、lookback、lookahead、前文 Token 回填。
- 单调时间和事件类型 logit processor。
- 粗位置 Token + 精细位置 Token。
- parser、model、postprocessor 和 exporter 分层。

不能照搬：

- osu! 的毫秒时间和对象词表。
- 现成 osu! 权重的输出层。
- 约 219M 参数、70 万步的大规模全量训练配置。
- osu! 特有的滑条、击打音效和坐标规则。

### 7.2 GOCT：1/48 拍对齐参考

项目：[stet-stet/goct_ismir2023](https://github.com/stet-stet/goct_ismir2023)

源码明确实现：

- Mel 频谱 hop size 为 `beat / 48`。
- 四拍窗口输入形状为 `80 x 192`。
- 谱面时间对齐到每拍 48 格。
- 连续 fine difficulty 条件。

只迁移 beat-aligned 数据表示。其模型较小、管线不完整且生成脚本仍偏研究代码，不作为主代码底座。

### 7.3 CM3P：预训练和评分器参考

项目：[OliBomby/CM3P](https://github.com/OliBomby/CM3P)  
核验状态：2026-01-30 有提交。

可迁移：

- 谱面事件、音频和元数据的多模态表示学习。
- masked beatmap language modeling。
- 谱面与元数据双塔对比学习。
- Ranked/Unranked 分类头。
- 相似谱检索、候选评分和训练集近邻检查。
- 先预训练谱面编码器，再用于生成器和评分器。

CM3P 本身不是音频到谱面的生成器，其 osu! parser、Tokenizer 和权重不能直接用于 Dynamix，需要建立 Dynamix 事件表示或跨游戏抽象表示。

### 7.4 Mug-Diffusion：条件组织参考

项目：[Keytoyze/Mug-Diffusion](https://github.com/Keytoyze/Mug-Diffusion)  
核验状态：最后提交为 2023-06-06。

可迁移：

- YAML 声明数值、枚举和布尔条件。
- 数值条件离散化后 embedding。
- 每项条件保留专用 missing Token。
- 训练时逐条件 feature dropout。
- 自动计算谱面难度和 pattern 特征。

不迁移：

- 固定 4K、`16 x T` 风格的稠密谱面张量。
- 旧式 latent autoencoder + 1000-step DDPM 主体。
- 旧 Stable Diffusion/Lightning 工程结构和 Windows 整合包方式。

该表示难以处理 Dynamix 三面、连续位置、宽度、同刻多 note 和零时长 Hold。

### 7.5 osu-dreamer：可选风格研究

项目：[jaswon/osu-dreamer](https://github.com/jaswon/osu-dreamer)  
核验状态：2026-07-14 仍有提交，已使用 PyTorch 2.10。

可参考：

- 约 6ms 一帧的稠密谱面信号与 latent flow/diffusion。
- 从谱面中分离 32 维 style latent。
- 通过跨窗口交换 style code 约束风格一致性。
- 多候选生成和连续几何建模。

不作为主干：其固定通道稠密信号不自然支持 Dynamix 同面同刻多个位置/宽度不同的事件，且精确 note 数和比例控制较弱。

### 7.6 DoDoDual 与 dodosu-gen：采音概念参考

- [dodobird1/dododual](https://github.com/dodobird1/dododual) 提出“采音检测 + pattern 生成”的两阶段架构，但 README 明确声明当前模型不工作、推理脚本不可用。
- [dodobird1/dodosu-gen](https://github.com/dodobird1/dodosu-gen) 可以运行，使用 CNN + BiLSTM + Self-Attention，在约 10.7ms 音频帧上预测 4K note 起点。
- dodosu-gen 源码仅标记 Hold 起点，不生成完整 Hold 时值，因此只能作为简单采音基线。

适合迁移的是采音辅助任务和密度阈值思路，不适合复用其输出表示。

### 7.7 BeatLearning：低优先级基线

项目：[sedthh/BeatLearning](https://github.com/sedthh/BeatLearning)

- 使用 100ms 分组、10ms 精度的预计算词表。
- 每轨每组最多编码两个事件。
- 使用 masked encoder、未来音频 foresight 和 tempo regression。
- README 已明确推荐使用更新的 Mapperatorinator。

其时间和事件容量不足以表达 Dynamix，保留为对照实验或教学参考即可。

## 8. 训练策略

### 8.1 训练数据准入

首轮训练只使用满足以下全部条件的 `set_raw` chart：

- `cid` 能关联 `list.xlsx`，具有分类难度和整数等级。
- XML 可解析，note 类型、时间、几何和必要字段可转换到规范事件表示。
- 对应全曲音乐 `<_id>m.mp3` 或 `<_id>m.wav` 存在且可解码。
- 不是已确认的重复谱、无价值 4K 高难转谱、服务器错误占位或空 XML。
- 左右 Region 字段存在且属于 `PAD/MIXER/MULTI`；侧面 note 类型满足 Region 约束。

以下数据不进入首轮训练：

- 180 张无 Excel 难度元数据的 XML，全部排除，不补伪标签。
- 16 个 0 字节 XML 和 10 个服务器错误 JSON 占位。
- 缺少全曲音乐的 chart。
- HOLD/SUB、Region 或其他结构规则异常且尚未人工确认的 chart。愚人节谱可保留在审计表中，但不进入首轮基线。

XML 正文可无损解析、仅编码声明错误的样本可以修复后保留；所有修复必须记录原文件哈希、修复规则和清洗后哈希，不修改原始副本。

### 8.2 数据切分

- 必须按歌曲目录分组切分训练、验证和测试集。
- 同曲不同难度不得跨集合，否则模型会通过音频记忆造成严重数据泄漏。
- 不跨歌曲目录做同曲合并。不同谱师采用的音源版本和写谱风格可能不同，即使音频 SHA-256 完全相同也按独立音乐样本处理。
- 音频 SHA-256 只用于完整性和重复审计，不作为 split 分组键；当前 13 组跨 split 的完全相同音频不作干预，评估时需把这一点作为已知边界记录。
- 记录每首歌的难度数量和可用参考谱关系。
- 划分时按 Ranked/Unranked、难度、左右 Region 组合和 chart 数做近似分层；具体比例由最终独立歌曲数决定，默认从 `90/5/5` 开始。

### 8.3 节奏规划实验

本阶段 GPU 训练不是完整谱面生成。首先完成的是固定 BPM、beat-synchronous log-Mel 节奏规划器；以下是保留用于对照的 v1 历史结构，不是后续主时间轴：

```text
音频 + tempo map
  -> 25 ms window / 5 ms hop log-Mel
  -> 每拍 12 个粗时间格
  -> 小型 Conformer/Transformer 编码器
  -> 每粗格事件存在、事件数、面、粗类型分布 + 4-way offset
  -> 恢复到每拍 48 格评估与条件输出
```

目标：

- 验证音频、base BPM 与 XML 固定 tick 坐标的换算实现。
- 建立 onset F1、事件数误差、正侧分布误差和类型分布误差基线。
- 检查不同难度与 Region 组合上的类别不平衡。
- 证明数据管线可以稳定复现，再投入稀疏自回归生成器。

该模型不负责最终位置、宽度和 Hold 时长，因此训练快、失败原因容易定位。v2 将复用音乐编码器，但以绝对毫秒接入稀疏事件解码器，加入 `side/type/pos/wid/duration_ms` 目标。

2026-07-17 已完成首轮实现与复评：

- 输入为 16 kHz、80 Mel、64 ms window、10 ms hop，按 BPM 插值到每拍 48 tick；窗口为 8 beats。
- 模型为 8 层、256 维 Conformer，共 12,212,751 参数；训练 2000 step，validation loss 从 2.87 降到约 1.86。
- 复评固定对每张 validation chart 取 8 个窗口，共 380,928 个有效 tick、17,152 个正 tick，正例率 4.50%。阈值扫描覆盖 `0.01-0.99`。
- 500/1000/1500/2000 step 的严格 F1 分别为 0.139/0.139/0.135/0.139；2000 step 的 Average Precision 为 0.0907。
- 2000 step 在 `±1 tick` 与 `±2 tick` 一对一容差下的 F1 分别为 0.196 和 0.268；`±2 tick` F1 从 500 step 的 0.212 持续上升，说明模型主要学到了事件邻域，尚未稳定定位到单个 tick。
- 正 tick 上的事件数准确率为 0.699、MAE 为 0.362。side F1 为 front 0.901、left 0.374、right 0.325；type F1 为 Tap 0.838、Hold 0.223、Chain 0.563。主面与 Tap 已明显学到，侧面和 Hold 仍受类不平衡影响，后续应使用训练集统计得到的逐类权重。
- 完整 presence checkpoint 对比位于 `D:\Dyffusion\runs\rhythm_conformer_medium_v1\validation_metrics_v2.json`；2000-step 多任务结果位于同目录 `validation_metrics_v3.json`，评估脚本为 `scripts/evaluate_rhythm.py`。

时间分辨率审计显示，4032 张谱中 91.22% 的单个 `1/48 beat` 小于 10 ms，而原特征 hop 为 10 ms、分析窗为 64 ms。因此受控实验使用了 25 ms window / 5 ms hop，并进一步改为“粗时间格 + `1/48 beat` 精细偏移”；结果证明结构调整比单纯缩短 hop 更有效。

25 ms window / 5 ms hop 的 2997 份新特征已全部缓存，失败 0，共 88,033,002 帧。相同 12.2M 模型和 2000-step 配置的固定 8 窗口复评结果为：严格 F1 0.1414、`±1 tick` 0.2113、`±2 tick` 0.2862、Average Precision 0.0838。相对 10 ms 基线，容差 F1 提升约 6%-8%，严格 F1 只小幅提升且 AP 下降，因此新缓存保留，但逐 `1/48 beat` presence 不再作为最终时间表示；下一版采用粗时间格 + 精细 offset。完整结果位于 `D:\Dyffusion\runs\rhythm_conformer_medium_5ms_v1\validation_metrics_v1.json`。

train split 的逐 tick 标签统计位于 `D:\Dyffusion\processed\v1\rhythm_target_statistics.json`。在有事件的 tick 中，front/left/right 正例率为 83.3%/17.8%/14.9%，Tap/Hold/Chain 为 69.2%/10.9%/31.3%。后续类不平衡消融使用平方根逆频率的温和 `pos_weight`：side `[1.0, 2.1457, 2.3903]`，type `[1.0, 2.8544, 1.4814]`；它必须与音频特征消融分开比较。

从 5 ms 的 2000-step checkpoint 以 `1e-4` 峰值学习率做 500-step 逐类权重微调后，严格/`±1`/`±2 tick` F1 提升到 0.1447/0.2216/0.2943；Hold F1 从 0.2219 提升到 0.2477，left/right 从 0.3737/0.3252 提升到 0.3824/0.3411，count 基本不变。权重有效，保留 `D:\Dyffusion\runs\rhythm_conformer_medium_5ms_weighted_ft_v1\checkpoint_0000500.pt` 作为逐 tick planner 的当前最佳 checkpoint；完整复评见同目录 `validation_metrics_v1.json`。

stride 4 粗格统计位于 `D:\Dyffusion\processed\v1\rhythm_target_statistics_stride4.json`：粗格 presence 正例率 14.76%，对应 `pos_weight≈6`；四个细 offset 的正例率为 49.5%/15.2%/19.6%/16.5%，使用平方根逆频率权重 `[1.0, 2.3643, 2.0286, 2.2467]`。粗时间 + offset 模型必须把输出还原到每拍 48 格后再与既有模型比较。

粗时间 + offset 的 12.21M Conformer 已完成 2000 step。固定每张 validation chart 8 个窗口时：

- 1000-step checkpoint 的严格/`±1`/`±2 tick` F1 为 0.2294/0.3060/0.3837，是 timing-F1 最佳快照。
- 2000-step checkpoint 的 Average Precision 为 0.1404、严格 F1 为 0.2263，count accuracy 0.694，side/type 略优，选为主 checkpoint。
- 相对 weighted 逐 tick 最佳，主 checkpoint 的严格 F1 提升约 56%，Average Precision 提升约 64%。validation 完整结果位于 `D:\Dyffusion\runs\rhythm_conformer_coarse_offset_5ms_v1\validation_metrics_v1.json`。
- 选定 2000-step 后只评估一次 held-out test。沿用 validation 阈值 0.35 时，严格/`±1`/`±2 tick` F1 为 0.1982/0.2629/0.3527；test Average Precision 为 0.1221、count accuracy 0.694。test 自身最优阈值仅作诊断，不作为主结论。报告位于同目录 `test_metrics_v2.json`。

当前主 checkpoint 为 `D:\Dyffusion\runs\rhythm_conformer_coarse_offset_5ms_v1\checkpoint_0002000.pt`；若单独追求 validation timing F1，可使用同目录 `checkpoint_0001000.pt`。实验已经进入平台期，不继续在当前 validation split 上反复调阈值。

随后对变速歌曲做了定点审计。以 `6674c204f0680b773ec07ea9` 为例，其 XML base BPM 为 80，音乐从后段变到约 260 BPM，但谱面仍只能沿用 base BPM 写作；`m_time>=10` 后 96.97% 的事件在固定 `1/48 beat` 网格上出现显著 residual。结论是：绝对音频时间公式正确，错误的是把固定 BPM 坐标解释成全曲局部拍网格。上述 checkpoint 因而只作为 v1 基线，下一轮使用 `D:\Dyffusion\processed\v2_ms` 的绝对毫秒标签重新训练。

v2 planner 的首选固定时间接口为：5 ms log-Mel -> 每 20 ms 一个粗格 -> 4-way 5 ms offset。评估容差也改用毫秒口径，例如严格 5 ms 格、`+/-5 ms`、`+/-10 ms`，不再用固定 BPM tick；最终事件仍保存为精确到 1 ms 的整数。

下一轮严格按以下顺序执行，避免把时间表示、tempo 推断和大模型预训练混成一个不可归因的实验：

1. **实现 absolute-time Dataset**：固定秒数窗口直接读取 v2 `time_ms`；复用 5 ms Mel 缓存，编码器每 20 ms 接收一个输入位置，监督 coarse presence/count/side/type 与 4-way 5 ms offset。
2. **A：ms-only 基线**：不给任何 BPM/phase 特征，先验证新数据层、毫秒评估和旧 Conformer 的可训练性。
3. **B：稳定曲双时钟**：稳定曲加入精确 base-BPM 的 bar/beat Fourier phase；113 首候选曲 phase masked，仅保留 ms 输入。B 必须与 A 使用相同 split、窗口、初始化策略和训练预算。
4. **按子集评估**：主报告包含严格 5 ms、`+/-5/+/-10/+/-20 ms` 的一对一 onset F1、Average Precision、count MAE、side/type F1，并分别报告 stable 与 variable candidate。候选曲禁止报告固定 tick 指标。
5. **决定是否做 C**：只有 B 总体优于 A、但 variable candidate 明显落后时，才只为候选歌曲生成带 confidence mask 的 soft local tempo sidecar，进行 B/C 对照。
6. **接稀疏 decoder**：B 的收益确认后，事件语法使用 `delta_coarse_20ms + offset_5ms + residual_1ms + side + type + pos + width + duration_ms`；先不接参考谱和 osu!mania 预训练。

审计阈值直接命中 137 张 chart；按 `song_id` 将候选标记传播到同曲所有难度后，共涉及 139 张 chart。train split 有 3789 张 chart，其中 128 张来自 variable candidate（3.38%）；训练时可将这部分温和过采样到约 10%，避免模型完全忽略少数变速/弥散模式。validation 的 4/124 和 test 的 7/119 保持自然分布，不重采样。总体指标必须同时附带分层结果，防止多数稳定曲掩盖候选子集退化。

上述计划已执行。固定每张 validation chart 8 个窗口的结果：

| 实验 | Step | AP | strict F1 | `+/-5 ms` | `+/-10 ms` | `+/-20 ms` | variable strict | variable `+/-20 ms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A：ms-only | 2000 | 0.0521 | 0.0966 | 0.1395 | 0.1862 | 0.3035 | 0.1039 | 0.2111 |
| B：stable base clock | 2000 | 0.7269 | 0.6867 | 0.6969 | 0.6975 | 0.7012 | 0.1080 | 0.3202 |

B-2000 只在 validation 选定后评估一次 held-out test，AP/strict/`+/-20 ms` F1 为 `0.6196/0.6176/0.6495`。当前主 checkpoint 为 `D:\Dyffusion\runs\rhythm_absolute_ms_b\checkpoint_0002000.pt`。结论是稳定曲精确 base clock 必须保留；候选曲没有退化，暂不投入实验 C。

### 8.4 稀疏事件 decoder 实验

首个 decoder 使用冻结的 B-2000 音乐编码器和 6 层 Transformer decoder，总参数 20.57M、可训练参数 8.29M。每个事件按以下字段 teacher-forcing：

```text
delta_coarse_20ms + offset_5ms + residual_1ms
+ side + type + position10 + width10
+ duration_coarse_20ms + duration_offset_5ms + duration_residual_1ms
```

- 固定窗口为 8 秒、最多 512 个事件。全库仅 26 张 chart 的任意 8 秒窗超过 512 事件，截断窗不训练 EOS；最大极端窗为 4362 事件。
- Hold 时值 p99 为 3313 ms；107 个超过 60 秒的极端值截幅并记录。20 ms 格事件数 head 使用 `0..14/15+` 共 16 类，避免单个 1267 事件极端格扩大词表。
- v2 使用 15% 前序事件去噪、side/type 少数类权重和 EOS 权重 16。1000-step test 的 delta/offset/residual 精确率为 `0.542/0.665/0.524`，side/type 为 `0.773/0.761`，width 为 `0.688`，Hold coarse duration 为 `0.459`。
- position 仍是主要短板：test 精确率 `0.034`，概率期望 MAE `1.125`。v3 ordinal 辅助只将期望 MAE 改善到 `1.113`，收益不足，未替换 v2 主 checkpoint。
- 当前稀疏主 checkpoint 为 `D:\Dyffusion\runs\sparse_decoder_v2\checkpoint_0001000.pt`。

自由运行必须使用 planner-guided time candidates。无 planner 的纯 greedy 会退化为高密度正面 Tap；接入 planner 与 count cap 后，Valanga 诊断窗自然生成 48 对目标 37，`+/-20 ms` F1 为 `0.800`。显式给定总量、side 和 type 配额时，remaining-budget mask 能精确满足配额；JACKY 诊断窗生成 19 对目标 19，时间 F1 `0.579`、匹配事件 side/type 准确率 `0.727/0.909`。这些是诊断样本，不代表全库生成质量。

完整可复现汇总位于 `outputs/training/phase3_results.md`/JSON，训练与评估脚本为 `scripts/train_sparse.py`、`scripts/evaluate_sparse.py`、`scripts/generate_sparse.py`。

Phase 4 已实现 8 秒窗、6 秒 stride 的全曲重叠推理，以相邻窗口中心中点划分事件所有权，因此重叠区不会重复。用户侧 `game_note_count` 会精确换算为内部事件预算，Hold 固定消耗两个游戏 note；side/type 配额通过 Region 合法性约束的运输表分配到各窗。生成结果直接交给确定性 serializer，`first death` 的 665 个事件导出为 684 个 XML note 资产，清洗阶段规范 parser 重读错误为 0。

held-out `first death` 在仅使用目标总物量和比例、不读取目标时刻时，全曲 `+/-20 ms` F1 为 `0.665`，匹配事件 side/type 准确率为 `0.912/0.710`。planner-only 模式已通过推断全曲 side/type 配额消除“全正面 Tap”坍缩，但事件总数仍高估为 942 对 665，因此当前可靠入口仍应要求用户给出目标游戏物量。

预算条件 v4 将剩余事件数、游戏 note 数、三面和三类型共 8 维状态输入 decoder。v4-1000 test 的 side/type 为 `0.780/0.765`，略高于 v2 的 `0.773/0.761`，但同一全曲自由运行的 timing/side 不变、type 和 position 略差，未替换 v2。完整结果见 `outputs/training/phase4_results.md`。

全曲自动物量现使用两层估计：planner 负责局部密度，train split 拟合的时长/难度/Ranked/Region 先验负责总量。validation 选出的融合在 held-out test 将逐谱 WMAPE 从 `22.77%` 降到 `15.97%`、相关系数提升到 `0.890`。配置为 `configs/full_song_planner_count_calibration.json` 与 `configs/full_song_count_prior.json`。显式用户游戏物量仍优先并绕过自动总量估计。

连续位置 v6 的 test teacher-forcing MAE 仅从 `1.124` 改善到 `1.122`，但 `first death` 全曲自由运行位置 MAE 从 v2 的 `1.039` 退化到 `1.126`，因此未替换 v2。后续几何必须使用 coarse+residual 或 mixture 等多峰表示，不能继续回归单一均值。

Phase 6 继续验证了三条几何路线：

- v7 在保留原 71 类位置头的同时加入 0.5 单位 coarse class 与类内 0.1 residual，并从 v2 warm-start。held-out test 层级位置 MAE 为 `1.259`，原分类分布期望为 `1.123`；`first death` 全曲位置 MAE 为 `1.067`，差于 v2 的 `1.039`。因此 v7 是明确负结果，checkpoint 仅作消融保留在 `D:\Dyffusion\runs\sparse_decoder_v7_hierarchical_position\checkpoint_0001000.pt`。
- v8 将当前事件几何因子化为 `p(position,width | selected side,type,history,audio)`：训练时使用当前目标 side/type，推理时使用经过 Region 与硬预算约束后真正选中的 side/type。新 embedding 零初始化并从 v2 warm-start。test position expectation MAE 从 `1.125` 小幅变为 `1.123`，width MAE 从 `0.270` 改善到 `0.247`。四首配对全曲位置 MAE 均值从 `1.152` 变为 `1.150`，一首略退化、三首略改善，收益不足以替换 v2。checkpoint 位于 `D:\Dyffusion\runs\sparse_decoder_v8_layout_conditioned_geometry\checkpoint_0001000.pt`。
- `generate_full_song.py` 已支持可复现的多候选几何采样、模型概率与同刻重叠重排，同时继续严格满足物量、side/type 配额和 Region 合法性。默认单候选路径与旧 v2 逐事件完全一致。但 `first death` 的 8 候选实验中，温度 `0.7/0.25` 的 oracle 位置 MAE 仍只有 `1.318/1.248`，均差于确定性期望 `1.039`；因此直接从现有 categorical head 采样没有有效上界，不应默认启用。

Phase 6 的精确表格、产物路径和决策见 `outputs/training/phase6_results.md`/JSON。`scripts/validate_generated_xml.py` 使用清洗阶段原 `parse_xml` 验证了 6 个代表 XML，错误与警告均为 0；报告为 `outputs/training/phase6_xml_validation.json`。

同曲其他难度作为可选参考谱的覆盖率已审计：train/validation/test 分别有 `36.1%/37.1%/31.9%` 的 chart 存在同歌曲目录下的 sibling chart，train 中共 503 首多难度歌曲。覆盖率足以训练带强 reference dropout 的可选分支，但不足以把参考谱设为强制输入；无参考推理必须始终保留。可复现统计脚本为 `scripts/analyze_reference_coverage.py`，产物为 `outputs/training/reference_coverage.json`。

Phase 7 已实现首个可选同曲参考分支 v9：把 sibling chart 按绝对毫秒对齐为 25 维局部 count/side/type/position/width/Hold/来源难度与 Region 特征，只注入 decoder memory，planner 仍保持 audio-only；训练使用 65% reference dropout。配对 test 子集上，v9 无参考相对 v2 的 loss 从 `2.5174` 降至 `2.4389`，但同一 v9 启用参考后仅变为 `2.4382`，position expectation MAE 为 `1.1237 -> 1.1236`，其余字段方向混合。Lapis 全曲有/无参考生成也几乎逐事件一致。因此 v9 证明了数据、dropout、CLI 与配对评估基础设施可用，但“20 ms 局部统计 + additive projection”没有形成有效参考条件，不晋升；未来若重做，应保留单个参考事件并使用 sequence encoder + 显式 cross-attention。详见 `outputs/training/phase7_results.md`。

同阶段加入了默认关闭的 planner anchor 局部放宽诊断。`--timing-relax-ms 0` 与原全曲路径逐事件完全一致；Lapis 上保守 `+/-40 ms` 融合未改变 `+/-20 ms` F1 且引入一处同面重叠，decoder 主导的放宽使 F1 从 `0.581` 降至 `0.134`。这说明当前自由时间头会累积漂移，不能在推理端简单解除 planner 锚定。planner-guided slots 继续作为默认；下一步若解决漏采音，应在训练时构造带噪 planner anchor，显式监督局部 correction 与插入/删除，而不是继续调推理权重。

Phase 8 将所有整数等级输入 decoder：正常等级同时使用线性值与有符号对数值，`41/1111/114514` 等 Unranked 特殊值不截断成同一 bucket；Ranked 精确 `rValue` 使用独立数值与有效 mask。v10 将等级注入 memory，v11 改为 decoder token，v12 再把 Ranked/Unranked、分类难度及左右 Region 直接注入 token，同时继续执行 Region 硬约束。v12 test 全体 loss 为 `2.4055`，重点 `HARD/MEGA/GIGA/TERA + 13-17` 子集为 `2.4723`，均优于 v2 的 `2.5266/2.5928`；关闭等级后重点 EOS F1 从 `0.2020` 降至 `0.1829`。当前可控 checkpoint 为 `D:\Dyffusion\runs\sparse_decoder_v12_direct_controls\checkpoint_0000500.pt`。

Phase 9 对实际导入游戏的 XML 做了视觉复核，确认旧默认几何路径不能使用：位置分类分布使用概率期望时，多峰不确定性会被平均到中心 `2.0`；宽度使用 argmax 时，最高频的 `1.0` 会每步胜出；生成结果再作为历史输入，最终形成长纵连。51 张精选原谱与 102 份 v2/v11 生成谱的中位数对比如下：

| 几何指标 | 精选原谱 | v2 生成 | v11 生成 |
|---|---:|---:|---:|
| 位置标准差 | 1.339 | 0.065 | 0.072 |
| 宽度 1.0 占比 | 62.9% | 100% | 100% |
| 同面连续完全相同几何 | 7.3% | 77.8% | 78.0% |
| 单谱位置种类中位数 | 118 | 4 | 5 |

这些旧 A/B 谱不具备风格评价价值，`outputs/quality/blind_v11_vs_v2/` 与 smoke 包已按用户要求删除，只保留上述聚合审计结论与可复用生成脚本。

几何规范以游戏实际语义为准：位置中心为 `2.0`，可行范围 `[-1.5,5.5]`，大多数位于 `[-0.5,4.5]`；宽度范围 `[0.1,8.0]`，大多数位于 `[0.2,6.0]`；两者统一量化为 0.1 的整数倍。清洗后事件仍含极少数历史/特殊越界值：5,080,998 个事件中有 8,940 个位置和 13,201 个宽度越界，编码时直接 clamp 到相应边界并记录，不扩展词表。

旧 v1-v12 数据集误用了位置 `[-1.0,6.0]`，虽然同为 71 类，但 class 原点错了 0.5。v13 改为 `[-1.5,5.5]`，从 v12 热启动时将 position 输入 embedding 与输出 head 整体平移 5 类，mask class 保持不变，再微调 500 step。初始化报告确认 `position_class_shift=5`；validation position argmax/expectation MAE 为 `1.230/1.081`，width MAE 为 `0.186`。checkpoint 为 `D:\Dyffusion\runs\sparse_decoder_v13_correct_geometry_range\checkpoint_0000500.pt`。

当前 logits 仍包含可用几何多样性。Emptiness 探针中，旧期望值解码的位置标准差/重复率/位置种类为 `0.072/74.6%/5`；位置温度 `0.25` 后变为 `1.136/6.7%/46`。位置温度 `0.25`、宽度温度 `1.0`、top-p `0.95` 时，宽度温度 `1.5` 会过度发散，不使用。生成器已支持独立 `--position-temperature`、`--width-temperature`、`--geometry-top-p` 与 collapse rerank，但旧确定性路径仍保持默认以便回归。

v13 已用 `Emptiness` GIGA 15 完成一次同条件全曲复核。保守候选参数为 position temperature `0.25`、width temperature `1.0`、top-p `0.95`、4 candidates、collapse weight `1.5`；选中 seed 为 `20260721`。对比结果如下：

| 几何指标 | 原谱 | v13 确定性 | v13 保守采样 |
|---|---:|---:|---:|
| 位置范围 | -0.8 至 4.5 | 1.8 至 2.2 | -0.1 至 4.1 |
| 位置标准差 | 1.417 | 0.076 | 1.099 |
| 位置种类 | 111 | 5 | 43 |
| 宽度范围 | 0.3 至 6.0 | 1.0 | 0.6 至 4.0 |
| 宽度标准差 | 0.738 | 0.000 | 0.284 |
| 宽度 1.0 占比 | 52.4% | 100% | 84.6% |
| 同面连续完全相同几何 | 13.5% | 72.4% | 5.3% |
| 最长完全相同几何纵连 | 16 | 41 | 3 |

这说明位置坍缩与连续纵连已基本解除，生成物不再只写中心附近的 1.0 宽纵连；但宽度仍明显偏窄、偏向 1.0，不能视为最终解决。4 个候选的 collapse penalty 均为 0，因此本次 `1.5` 权重没有实际参与排序，最终仍按模型几何对数概率选择；后续应在多首人工试听后重标定该 penalty，而不是仅凭这一首调阈值。生成 XML 为 `outputs/training/phase9_v13_emptiness_sampled.xml`，清洗阶段解析器校验为 0 errors / 0 warnings；完整统计在 `outputs/training/phase9_v13_emptiness_geometry_comparison.json`，通用对比入口为 `scripts/compare_geometry_files.py`。

### 8.5 Phase 10：侧宽、同押与局部模式

用户人工确认游戏视觉语义：相同 XML `m_width` 数值下，侧面视觉宽度约为正面一半，因此正面常用宽度基准为 `1.0`，左右侧为 `2.0`。51 张精选谱审计验证了这一点：正面宽度中位数/众数均为 `1.0`，左侧与右侧均为 `2.0`。v14 起训练空间将侧面宽度除以 2，XML 输出时自动乘回 2 并 clamp 到 `[0.1,8.0]`；这是内部坐标规范，不是最终用户控制项。v14/v15/v16 的生成谱正/左/右宽度中位数均稳定为 `1.0/2.0/2.0`。

旧 planner 的 20 ms count head 能预测一个粗格有几个事件，但 fine-offset 目标只有二值“是否有音”，全曲生成又把多个事件分配到不同 5 ms 子格，导致 v13 全曲只有单押、三面轮流出现。全量 `4032` 张 rhythm chart 的 5 ms multiplicity 审计见 `outputs/training/multiplicity_target_audit.json`：正 onset 内 `1/2/3/4/5+` 占 `68.1%/24.8%/5.5%/1.23%/0.34%`。精选 51 张合计有 `67.8%` 事件位于 chord，`44.0%` 时刻为多押；chord 中 `44.8%` 跨面。Emptiness 本身是跨面结合很强的特例：原谱 chord 事件占 `52.8%`，跨面 chord 占 `72.1%`，不得把该比例当作全局目标。

v14 在全部训练集上新增每个 5 ms 子格的 multiplicity head，并让 side/type 头显式条件于当前 timing；同时修复 side/type 运输表“取第一个可行解”导致 Hold 全塞入右侧、正面 Hold 为 0 的问题。训练 2000 step，checkpoint 为 `D:\Dyffusion\runs\sparse_decoder_v14_learned_chords\checkpoint_0002000.pt`。最终 validation side/type accuracy 为 `81.4%/76.0%`，width MAE `0.240`，chord precision/recall `21.5%/25.5%`。Emptiness 自由生成 chord 事件占比从 v13 的 `0%` 提升到 `35.0%`，但跨面 chord 仅 `12.6%`，只有二押。

v15 再新增 `fine x side multiplicity` 头，直接从音频条件特征预测每个 onset 的正/左/右事件数；total multiplicity 决定总 chord size，side multiplicity 只分配三面，不允许改变总物量。checkpoint 为 `D:\Dyffusion\runs\sparse_decoder_v15_learned_side_chords\checkpoint_0002000.pt`。8 张跨 Ranked/Unranked、PAD/MIXER/MULTI 的分层自由生成中，chord 事件占比范围 `29.4%-54.8%`、中位 `43.4%`，证明模型会随歌曲变化而非套固定 chord 比例；但跨面 chord 范围异常集中在 `81.8%-92.8%`，且 3+ 押几乎没有。完整配对表为 `outputs/training/phase10_v15_layout_probe_summary.md`/JSON，8 份 XML 均为 0 errors / 0 warnings。

v16 将 multiplicity 类别从 `0..15` 压缩为 `0,1,2,3,4,5+`，并依据全量频率提高 3+ 与 side-zero 权重，训练 2000 step；checkpoint 为 `D:\Dyffusion\runs\sparse_decoder_v16_compact_chord_classes\checkpoint_0002000.pt`。最终 validation chord precision/recall 为 `26.1%/33.6%`，side-slot precision/recall 为 `18.9%/72.5%`，但 Emptiness 自由生成仍几乎只有 1/2 押且跨面偏高。用户实际导入查看后明确认为 v15 整体优于 v16，因此 v16 不替换 v15。后续模型选择以人工可玩性为准，不因 teacher-forcing 指标较好而晋升。

当前人工复核发现三项新问题：

1. v15/v16 仍喜欢在相同位置连续写 note，同刻双纵/三纵也偏多。精选 51 张逐谱中位的同面连续同位置率为 `8.0%`、chord 同位置 pair 为 `2.4%`；Emptiness v15 为 `20.5%/23.2%`，v16 为 `33.7%/34.3%`。v16 同面最长位置 run 达 18，明显不可接受。审计脚本为 `scripts/analyze_pattern_repetition.py`，结果为 `outputs/training/phase10_pattern_repetition_audit.json`。
2. Tap 与 Hold 会形成长块：一大段 Tap 后集中写 Hold，再切回 Tap。当前 side/type 总配额虽正确，但逐事件消耗顺序缺少局部多样性约束。MIXER 仅允许 Chain，不应套用 Tap/Hold 重复惩罚。
3. v15 输出文件过多，不适合人工挑选。实验 JSON/XML 应归档到版本子目录，`outputs/playtest/current/` 只保留少量当前推荐候选、音乐、背景与简短说明。

生成器已加入默认关闭的近期同面 position 排斥、同刻 chord-position 排斥和 Tap/Hold 同面 run 惩罚参数。multiplicity/side-composition 概率采样也已加入实验接口，但尚未证明优于 v15 MAP，不得晋升。

Phase 11 已在同一 v15 checkpoint、timing、物量和 seed 下完成惩罚 A/B。Emptiness baseline 的同面连续同位置率/chord 同位置 pair 为 `20.9%/24.3%`；medium（position `0.20`、chord-position `0.40`、type `0.50`、free-run `2`）降为 `9.1%/6.7%`；type-strong（前三项为 `0.20/0.40/1.00`，free-run `2`）降为 `8.7%/6.0%`，正面 Tap/Hold switch rate 约 `28.6%`。free-run `1` 的 type-early switch rate 达约 `37.2%`，有机械交替风险，已淘汰。medium 与 type-strong 都只作为人工候选，尚未设为正式默认。

额外 strong 探针显示惩罚没有在所有歌曲上过度压制位置：Nacreous Snowmelt、Alb、Angel's Salad 的同面连续同位置率分别为 `6.5%/7.2%/7.0%`，chord 同位置 pair 为 `3.1%/2.8%/6.3%`。前两者接近精选 51 张中位 `8.0%/2.4%`；Angel's Salad 与 Emptiness 的 chord 位置重合仍偏高，需由试玩判断。五张候选均通过生成 XML 校验，合计 `0 errors / 0 warnings`。当前精简试玩集位于 `outputs/playtest/current/`，每张只保留 XML、全曲音乐、背景和简短说明。

下一步顺序固定为：先人工比较 Emptiness medium/type-strong，并检查另外三张 strong 是否机械或破坏音乐性；据此选择惩罚 preset 后，再处理 3+ 押不足和建立新的固定匿名 A/B 集。人工确认前不继续批量生成，也不把惩罚设成最终用户控制项。

相关工具与产物：

- `scripts/analyze_layout_conventions.py`：正侧宽度、chord size、跨面组合。
- `scripts/audit_multiplicity_targets.py`：全量 5 ms multiplicity 频率。
- `scripts/summarize_layout_probe.py`：多曲生成/源谱配对汇总。
- `scripts/analyze_pattern_repetition.py`：同位置纵连、chord 位置碰撞、Tap/Hold run。
- `outputs/quality/selected_layout_conventions.json`：精选 51 张布局约定。
- `outputs/training/phase10_v15_layout_probe_summary.md`：v15 八曲分层探针。
- `outputs/training/phase10_pattern_repetition_audit.json`：v13/v15/v16 重复模式对比。
- `outputs/training/phase11_v15_penalty_xml_validation.json`：五张 Phase 11 候选 XML 硬校验。
- `outputs/training/phase11_v15_penalty_candidate_pattern_audit.json`：五张候选重复模式审计。
- `outputs/playtest/current/`：当前仅需人工复核的五张候选及资源。

### 8.6 Phase 12：Region 条件布局与采音架构

用户复核 5 张 Phase 11 候选后确认：`type_strong` 的位置/类型打散力度可以，medium 改善不足；但生成谱仍普遍缺少真正可玩性。新问题不是继续提高同位置惩罚能解决的：PAD/MULTI 侧面会突然形成高频独立音流，纯侧面段和正/左/右轮替过多；整体仍偏单乱、多押不足；MIXER 侧面则应允许快速 Chain，但应尽量避免同侧同刻多押；planner 仍会多采或漏采音。

`scripts/analyze_region_layout_patterns.py` 对全部 4032 张训练谱、精选 51 张和 5 张生成谱按整数毫秒 onset 做了 Region 条件审计，结果为 `outputs/training/phase12_region_layout_pattern_audit.json`。关键数字：

- 精选 51 张的 chord onset/event 比例为 `33.1%/53.5%`；5 张生成谱只有 `17.2%-30.3%/29.4%-46.5%`，确认整体多押不足。
- 精选谱 onset 布局为正面独立/正侧结合/纯侧面 `74.7%/12.4%/12.9%`；生成谱纯侧面为 `20.8%-36.1%`。Emptiness 为 `30.6%`，Alb 为 `36.1%`，不是个别截图错觉。
- 精选 PAD 侧面 active onset 有 `53.1%` 与正面同刻配合，侧面 `<=125 ms` 快速转移为 `14.7%`、IOI 中位 `292 ms`；生成 Emptiness PAD 仅约 `15%` 与正面配合，快速转移约 `37%`、IOI 中位 `155 ms`，符合“侧面突然一大坨”的人工观察。
- 精选 MIXER 同侧同刻多事件率仅 `0.02%`，全量也只有 `1.08%`；生成谱为 `3.8%-5.5%`。因此 v17 将 MIXER 同侧同刻数量上限设为 1，这是由数据与游戏写法共同支持的内部合法性，不是用户控制项。
- 精选 MULTI 的侧面快速转移 `<=125 ms` 为 `9.0%`、IOI 中位 `319 ms`；Angel's Salad 生成谱为 `35.7%/170 ms`，同样明显过密。

已定位两个直接工程根因：

1. v15 的 `fine_side_count` 把零类权重设为 `0.01`，validation side-slot precision/recall 仅 `10.3%/78.4%`。该目标明确鼓励“宁可乱报侧面也不要漏侧面”，不适合做硬 side hint。
2. planner 的 side/type BCE 使用正类权重，但全曲推理直接将加权 logit 的 sigmoid 当真实概率累计预算。加权 BCE 的校准概率应先从 logit 减去 `log(pos_weight)`；未校准会系统性抬高左右侧。以 Alb 为例，源谱正面事件约 `74.8%`，当前生成仅 `54.8%`。

v17 配置为 `configs/sparse_decoder_v17_joint_onset_layout.yaml`。它移除独立 `fine_side_count` 硬 hint，在每个 onset 的第一个事件上预测联合布局类：正/左/右各取 `0/1/2/3+`，共 64 类。多押数量也改为两阶段目标：planner 负责 onset，positive multiplicity head 只在真实 onset 上学习 `1/2/3/4/5+`。训练按用户要求在 step `5024` 停止，最新完整 checkpoint 为 `D:\Dyffusion\runs\sparse_decoder_v17_joint_onset_layout\checkpoint_0005000.pt`。v17-5000 validation 的 layout accuracy 为 `85.56%`、side precision/recall 为 `89.84%/90.74%`、pure-side accuracy 为 `92.03%`、positive chord precision/recall 为 `64.75%/49.69%`；但自由生成仍因 exposure collapse 与旧预算分块失败，不能晋升。

单纯把旧 v15 从 2000 step 延长并不充分：旧配置每张 chart 只固定抽 2 个 8 秒窗，更多 step 会重复相同片段；而 v15 validation loss 在约 1000-2000 step 已基本平台。v17 将训练覆盖增至每 chart 8 个窗并训练 8000 step。独立 planner 对照 `configs/rhythm_absolute_ms_b_long.yaml` 从 B-2000 初始化，每 chart 从 4 增至 12 个固定窗。固定 seed、同一批 validation 窗的 2000-step 对比仅从 AP `0.7262` 升至 `0.7296`、strict F1 `0.6875` 升至 `0.6879`、`+/-5 ms` F1 `0.6976` 升至 `0.7012`；收益太小，已在 long-2000 停止并保留 checkpoint，没有浪费余下 6000 step。v17/v18 训练和生成进程均已停止。

本地参考项目对采音的处理说明后续仍需改架构：Mapperatorinator 将时间 token 与事件联合自回归，使用约 16.4 秒音频上下文、上一窗 token 预填、未来音频和训练期随机时间偏移；其 super timing 会整曲推理 20 次再平均。osu!dreamer 使用约 24.6 秒稠密扩散上下文。当前 Dyffusion 的 8 秒冻结 planner 硬候选会限制 decoder：planner 漏掉的 onset 很难恢复。长覆盖对照后，优先实验“重叠窗 planner 概率集成 + 可学习 anchor correction”，再比较 12-16 秒联合时间/event decoder；不直接照搬 4K latent diffusion，因为三面 Region 和稀疏结构不同。

暂停时的完整证据、失败探针和当时未验证代码状态见 `outputs/training/phase12_pause_status.md`。该清单已在 2026-07-20 全部执行：累计配额代码通过测试，但 v17-5000 自由解码仍失败，因此进入 Phase 13。

1. 先对刚写入的累计配额调度运行 compile/test；该代码尚未验证。
2. 用 v17-5000 只生成 Emptiness、Alb、Angel's Salad 三张 strong 探针。
3. 用本节审计比较 chord、正侧结合、纯侧、PAD/MULTI 快速侧流和 MIXER 同侧多押；自动结构未改善前不得加入试玩目录。
4. 若解码预算成立，再决定是否恢复 v17 训练；采音侧优先做重叠窗概率集成和可学习 anchor correction，不再只增加旧 planner 步数。

### 8.7 Phase 13：音频直连三面布局与 Region 校准

v17 的 teacher-forcing layout 指标较好，但去掉旧预算后自由生成会塌成 `100%` 正面；恢复旧预算又会按全曲配额分块，制造长纯侧段。根因是 onset layout 依赖自由自回归历史，存在明显 exposure bias，而 planner 多标签 side 概率也不是可直接累计的事件比例。

v18 在 `SparseEventGenerator` 中新增 audio-aligned onset layout head：直接从对应 20 ms 音频 memory 的 4 个 5 ms offset 预测 64 类正/左/右联合布局，训练目标复用 `fine_side_event_count`，不修改清洗数据。自由生成优先使用该头，decoder 继续负责 type、位置、宽度和 Hold 时值。左右 Region 相同时，左右镜像布局合并为同一概率组，再按已生成左右数量选择等价方向，避免 Alb v18 初版出现 `200/0` 的单侧坍缩。

未校准 v18-1000 对 MIXER/MIXER 的 Alb 已能将最长纯侧段从 v17 的 `31` 降到 `3`，但 PAD/MULTI 几乎不写侧面。validation 审计确认 deterministic argmax 的侧面 onset 仅 `2.6%`，真实为 `30.1%`，尽管 NLL 概率本身接近校准。因此新增 `scripts/calibrate_audio_onset_layout.py`，按 validation 的无序 Region 组合拟合 decision bias；生成时通过 `configs/audio_onset_layout_calibration_v18.json` 自动选择，不读取歌曲身份、试听集目标谱或原谱 side 数量。相同脚本还将 `2+` multiplicity 的 validation 发生率从 `29.5%` 校准到 `32.9%`（目标 `33.3%`）；额外 `3+` 偏置虽改善 validation，却在自由生成中让 Angel's Salad 三押升到 `14.1%`，因此默认明确设为 `0`。

当前自动候选使用：

- checkpoint：`D:\Dyffusion\runs\sparse_decoder_v18_audio_onset_layout\checkpoint_0001000.pt`
- 配置：`configs/sparse_decoder_v18_audio_onset_layout.yaml`
- Region 校准：`configs/audio_onset_layout_calibration_v18.json`
- 三张 XML/JSON/审计：`outputs/training/phase13_v18_final_probe/`

三张探针均为 XML `0 error / 0 warning`，且 MIXER 同侧同刻多事件率均为 `0`：

- Emptiness：正/左/右 `1430/385/128`，chord onset `26.8%`，正侧同刻 `22.2%`，纯侧 `12.2%`，最长纯侧段 `4`；原谱对应为 `32.0%/22.0%/30.8%/21`。生成更保守，但不再形成长纯侧块。
- Alb：正/左/右 `1280/346/336`，chord onset `19.1%`，正侧同刻 `16.6%`，纯侧 `23.2%`，最长纯侧段 `7`；原谱为 `24.5%/7.7%/25.2%/15`。全局与局部布局已接近合理范围。
- Angel's Salad：正/左/右 `2281/219/215`，chord onset `30.3%`，正侧同刻 `21.0%`，纯侧 `0.20%`，最长纯侧段 `1`；原谱为 `31.8%/16.3%/11.0%/6`。MULTI 侧面仍偏保守，但正侧结合已成立。

v19 尝试对含侧 layout 类加权，从 v18-1000 初始化训练至 step 500；validation side recall 只从 `69.5%` 升到 `70.4%`，收益过小，已停止并保留 `D:\Dyffusion\runs\sparse_decoder_v19_audio_onset_weighted\checkpoint_0000500.pt`，不作为当前候选。

下一步优先级：先人工试玩上述三张 v18 final XML；若布局方向成立，再将 planner 改为重叠窗概率集成/可学习 anchor correction。Emptiness/Alb chord onset 仍略低于原谱，PAD/MULTI 快速侧面转移又偏低，不能仅靠继续提高 side 或 multiplicity bias 解决。

### 8.8 预训练与领域适配

这是 sparse decoder 跑通后的后置阶段，不阻塞当前 absolute-time planner 和 Dynamite 单域生成基线。建议顺序：

1. 先用清洗并完成歌曲级切分后的 `set_raw` Dynamite 自制谱跑通三面事件解码器；不得混入 `set_test`。
2. 建立共享的跨游戏参考谱绝对毫秒表示。
3. 在较大 osu!mania 数据上预训练音乐采音、Hold 时值、局部密度和谱面语言表示。
4. 冻结或低学习率微调音乐编码器，重点训练三面、位置、宽度和类型逻辑；比较 LoRA、adapter、部分解冻与完整微调。
5. 未来取得 `dyn` 官方谱后，保留来源条件并比较“仅自制谱”“仅官方谱”“联合训练”三种设置。

首版模型建议从约 30M-80M 参数起步。学校集群更适合做多组消融、候选生成和超参数搜索，而不是盲目扩大模型。

### 8.9 数据增强

可考虑：

- 左右侧互换。
- 合法的正面位置镜像。
- 音频与谱面同步的 time stretch。
- 小幅 pitch shift。
- 条件 dropout 和参考谱 dropout。
- 同曲不同难度互为参考谱。

增强必须同步变换音频与整数毫秒时间，保留 Hold 时值和零时长 Hold 语义；不得依赖不存在的 tempo map。
左右侧互换时，必须同时交换 `m_leftRegion/m_rightRegion`、左右事件和所有分面统计，不能只交换 note。

## 9. 验证与评估

### 9.1 生成质量机制

谱面没有唯一正确答案，因此目标谱逐事件 MAE/F1 只用于诊断模型是否理解时间、类型与几何，不能单独用于选择最终生成模型。正式质量判断采用四层机制：

1. **硬规则过滤**：XML 可解析、Region/type 合法、Hold/SUB 正确、物量与用户预算一致，并排除明显越界、同刻严重重叠和不可执行结构。
2. **候选生成**：同一输入生成多个受控候选。候选差异优先来自参考谱开关/不同 sibling、布局预算、未来的 planner 候选槽放宽和学得 proposal；现有直接 categorical geometry sampling 已证实无效，不作为主要多样性来源。
3. **无答案自动评分**：组合音乐采音置信度、局部密度曲线、Region 合法性、几何重叠、三面切换负担、Hold 可读性、目标难度一致性和训练集近邻新颖性。该评分不得读取被评目标谱的逐事件答案。
4. **固定集盲测**：使用约 `10-15 Ranked + 10-15 Unranked` 的代表性谱面，每个样本对不同模型候选做匿名 A/B 或小规模排序。最终报告同时保留总体胜率，以及 stable/variable、难度、Region 组合和 Ranked/Unranked 分层结果。

固定风格集由 `work/selected_maps.txt` 经 `scripts/build_quality_listening_set.py` 自动解析为 `configs/quality_listening_set.csv`，再由 `scripts/prepare_quality_listening_set.py` 补齐标题、难度、Region、Ranked 与 variable candidate 信息，输出 `outputs/quality/listening_set.json`。当前有 51 张可用谱：26 Ranked-style、25 Unranked-style；Annihilator 的源 XML 为 0 字节，已排除；风屿通过 `configs/difficulty_overrides.json` 使用用户确认的 TERA 18。评测风格分组与训练 Ranked 元数据分开，ULTiMATE INFLATiON 等不改训练标签。

`scripts/analyze_selected_style_profiles.py` 提取密度、正侧/类型比例、切面、同押、留白、IOI、宽度、Hold 时长和 layout bigram entropy。旧 v2/v11 匿名基线因确定性几何坍缩已删除；待 v13 多样化解码 preset 确认后重新生成。自动风格距离仅作辅助，人工 A/B 为最终依据。

人工结果使用成对偏好而不是绝对分数，至少记录：整体更好、节奏采音、可读性、三面布局、几何、难度符合度和明显问题。样本积累后再训练 reference-free quality critic；在此之前只使用透明的规则评分，避免用少量主观数据过拟合一个不可靠总分。

### 自动化硬指标

- XML 能被标准解析器加载。
- ID 满足对应格式版本的引用规则；不得强制所有历史谱跨三面全局唯一或连续。
- Hold 只链接同面 SUB。
- 左右 `Region` 只取 `PAD/MIXER/MULTI`，且侧面 note 类型符合 Region 约束。
- Hold 时长非负，零时长不被删除。
- `time/pos/wid` 满足范围和量化要求。
- 目标游戏 note 数及比例误差。
- 同刻事件和几何重叠规则。

### 模型指标

- 采音 F1/precision/recall，按固定毫秒容差一对一匹配；主报告至少包含严格 5 ms 格、`+/-5 ms`、`+/-10 ms` 和 `+/-20 ms`，并报告 Average Precision。
- presence 以外同时报告 count MAE、side/type F1；stable 与 variable candidate 必须分层报告，后者不得使用固定 BPM tick 指标。
- Hold 时值误差。
- 面、类型、位置和宽度分布距离。
- 目标等级预测 MAE。
- Ranked 分类或排序准确率。
- 与训练谱最近邻的相似度，检测近似复制。

### 人工评估

- 音乐性。
- 可读性与可玩性。
- 三面切换合理性。
- 难度与标称等级一致性。
- Ranked 质量倾向。
- Unranked 创新性。
- 与已有谱面的重复程度。

最终质量必须由有经验的 Dynamix 谱师试玩和成对比较。后续可以将这些偏好数据训练为候选重排器。

## 10. 实施阶段

### Phase 0：数据审计

- 已完成原始数据传输、首次 inventory、物量统计和初步清洗；原始副本保持只读。
- 已统计谱面数、难度、物量、字段缺失和主要结构异常。
- 已明确排除无难度元数据、空 XML、服务器错误占位和无训练价值转谱。
- 已完成音频 SHA-256 审计；不做感知指纹或跨歌曲目录合并。
- 明确排除 `set_test`，当前 inventory 只扫描 `set_raw`。
- 对账 154 个“有 `set_raw` 目录但无 Excel 行”的歌曲目录，以及 1 个“`info.isTest=false`、有 Excel 行但无 `set_raw` 目录”的正式谱记录。
- 处理 3 个资源命名/缺失异常和 1 个 Unranked 非零 `rValue` 异常；所有修正写入可追溯清洗报告，不直接改原始副本。

### Phase 1：训练集冻结与格式工具

- 已生成 v1 `train_manifest`：固定原始文件哈希、清洗状态、元数据、音频 SHA-256、数据切分和排除原因。
- 已实现读取左右 `PAD/MIXER/MULTI` 的 XML parser、规范事件转换、XML serializer 和全量 validator。
- 已实现零时长 Hold、SUB 链接、Region/type 合法性和物量口径检查。
- 已完成 4040 张 parse -> serialize -> parse 语义往返测试，失败 0；serializer 重新分配每面独立 note ID，不泄漏源 ID，零时长 Hold 仍写为 `HOLD + SUB`。

### Phase 2：音频对齐与节奏规划基线

- 已完成 10 ms beat-synchronous Mel 数据管线和 12.2M Conformer pilot。
- 已加入严格、`±1/±2 tick` onset F1、阈值扫描与 Average Precision 复评。
- 已完成 25 ms window / 5 ms hop、逐类权重和粗时间 + 精细 offset 三组受控实验；粗格 + offset 明显胜出。
- 已系统评估事件数、正侧和类型分布头；count accuracy 在 validation/test 均约 0.694，侧面与 Hold 仍是较弱的少数类，完整稀疏解码器需继续使用逐类权重。
- 当前本机训练瓶颈是每个窗口重复加载整首 5 ms 特征。正式扩大训练前应按歌曲成组生成多窗口，或将特征切成可随机读取的分块，减少重复 I/O。
- 已确认绝对时间公式与 `BPM=m_barPerMin*4` 无例外；已确认游戏谱不支持 tempo map，固定 BPM tick 实验降为历史基线。
- 已生成并验证 `D:\Dyffusion\processed\v2_ms`，事件时间和 Hold 时长统一为 1 ms 整数。
- 已完成 XML+音频局部 tempo 原型：`[120,240)` 规范 BPM 可作为带置信度的软辅助；当前拍相位精度不足，不作为硬标签。
- Phase 2 planner 不生成位置、宽度和 Hold 时长；这些字段已在 Phase 3 稀疏 decoder 接入。

### Phase 3：无参考谱稀疏生成器

- 已完成独立 absolute-time Dataset、A/B planner、stable/variable 分层评估和 10% 候选过采样；旧 beat Dataset 未被破坏。
- B 显著优于 A，variable candidate 未退化，因此 C tempo sidecar 暂停。
- 已完成 `delta_coarse_20ms/offset_5ms/residual_1ms/side/type/pos/wid/duration_ms` 稀疏 decoder v1-v3 和 teacher-forcing validation/test。
- 已实现 Region/type、单调时间、窗口边界、planner count cap、显式剩余配额和全窗预算时间槽约束。
- 已完成全曲重叠分窗、中点所有权拼接、精确游戏物量换算、Region 合法配额和最终 XML 全曲导出。
- 已完成全曲 planner count 校准和难度/时长/Region 总量先验；自动物量仅作为建议值，显式用户物量仍是可靠控制。
- 已完成第一轮多峰位置与候选采样消融；尚未完成：学得的几何 proposal/critic、参考谱条件、更广泛的全曲人工可玩性评估。

### Phase 4：控制能力

- 已将用户侧总游戏 note 数、正/左/右比例和 Tap/Hold/Chain 语义事件比例转换为精确内部配额；Hold 严格消耗两个游戏 note。
- 已完成预算状态训练 v4 消融，但未改善全曲自由运行，因此 v2 仍为主 decoder，硬剩余预算继续作为可靠控制层。
- 难度估计与生成后校准。

### Phase 5：参考谱与预训练

- 已完成首个同曲其他 Dynamite 难度上下文 v9 消融；局部统计 additive projection 无明显条件收益，不晋升。下次应使用保留事件身份的 sequence encoder + cross-attention。
- osu!mania 跨格式参考编码。
- 大规模 osu!mania 预训练和 Dynamix 领域适配。

### Phase 6：质量系统

- 已实现多候选生成与无答案启发式重排基础设施，但直接 categorical sampling 的 oracle 仍差于确定性解码，默认关闭。
- 学得的几何 proposal/critic；训练时必须使用歌曲级 split，避免用 held-out 目标谱参与重排。
- Ranked 质量排序器。
- Unranked 新颖性评分器。
- 专家试玩与偏好数据回流。

## 11. 合作需求

项目最需要以下角色：

- Dynamix/Dynamite 资深谱师：定义可玩性规则、试玩候选谱、提供成对偏好。
- 熟悉社区数据的开发者：协助数据导出、字段解释和格式兼容。
- 音乐信息检索/生成模型开发者：音频对齐、事件模型、预训练与评估。
- 工程开发者：数据管线、XML 工具、训练集群和推理界面。

可用于询问合作意向的简短介绍：

> 我在调研一个 Dynamix/Dynamite AI 辅助写谱工具：输入音频、BPM、目标难度和可选参考谱，生成三面 Tap/Hold/Chain XML。现阶段已经完成格式、数据清洗和初步节奏规划实验，计划使用绝对毫秒音频对齐、稀疏事件生成、可选跨游戏参考谱以及规则/难度/质量评分。项目不会把 AI 输出直接当作 Ranked 成品，需要谱师试玩与人工修改。如果有人愿意协助数据格式、谱面规则、模型开发或试玩评估，欢迎一起讨论。

## 12. 当前决策摘要

- 项目可行，建议从辅助写谱和多候选生成切入。
- 主干采用 Mapperatorinator 式稀疏事件生成，不复刻 Mug-Diffusion 主模型。
- 规范时间轴为 1 ms 整数绝对音频时间；planner 使用 20 ms 粗格 + 4-way 5 ms offset。base BPM 只用于 XML 双向转换，不作为变速歌曲的训练拍网格。
- 节拍折中采用双时钟：绝对毫秒为权威；稳定曲使用 XML base BPM 的精确 bar/beat phase Fourier 特征，113 首高可信变速/弥散候选关闭该 phase。正式 A/B 已证明该特征有效且候选子集未退化，因此局部 tempo sidecar C 暂停。
- 采音是辅助任务，不是硬性前置阶段。
- Hold 内部表示为起点 + 时长，零时长完全保留。
- 左右侧 Region 必须显式保存：PAD 仅允许 Tap/Hold，MIXER 仅允许 Chain，MULTI 允许三类 note；训练、增强、解码和导出都执行该硬约束。
- 直接生成结构化事件，XML 由确定性 serializer 输出。
- 数量和比例使用预算式约束解码。
- 参考谱使用跨游戏时间轴编码，不直接映射轨道到三面。
- Ranked/Unranked 使用不同的候选评分策略，不只是一枚条件 Token。
- 不训练谱师身份；谱师字段只作为输出文本元数据。
- 当前 `dym` 仅包含 Dynamite 自制谱；本阶段只处理 `set_raw`，`set_test` 不清洗、不统计、不训练。
- Dynamix 官方谱未来放入独立的 `dyn` 数据源，保留来源标签后再评估联合训练。
- 数据副本已在 `F:\dym` 完成 checksum 校验并保持只读；v1 manifest 已冻结为 4040 张规范事件谱，其中 4032 张进入节奏规划数据集；当前主训练输入为 `D:\Dyffusion\processed\v2_ms`。
- 180 张无 Excel 难度元数据的 XML 全部忽略，不进入训练。
- 当前先用现有 Dynamite 数据验证 absolute-time planner 和稀疏 decoder；osu!mania 预训练在单域基线跑通后用于领域适配，不从零训练大型通用基础模型。
- 数据切分按歌曲目录进行；不跨目录合并同曲，音频 SHA-256 只用于审计。
- absolute-time A/B 已完成，B-2000 为当前 planner；采用非零几何采样温度后，人工检查目前认为 v18-1000 整体优于 v16，v17 不晋升。v18 继承 Ranked/Unranked、分类难度、全部整数等级、可选 Ranked 精确等级及其 mask、左右 Region 控制，并将 5 ms onset 的三面联合布局直接连接到音频 memory。
- 当前自由运行必须结合 planner-guided time candidates；纯 greedy 已确认会曝光偏差退化，不能作为演示或质量结论。
- 固定风格集已冻结为 51 张可用谱。旧 v2/v11 匿名基线因几何坍缩已删除；当前 v18 重点处理同位置纵连、同刻空间重合、Chain/non-Chain 夹心、Tap/Hold 短间隔“子弹”和略高的正侧同刻结合。短间隔 Chain-Chain 本身合法，不施加“子弹”惩罚。只向 `outputs/playtest/current/` 投放少量人工候选；通过人工筛选后再重建固定集。后续 style/quality critic 使用人工偏好；参考谱若继续则使用事件序列 cross-attention。planner 漏采音需训练显式 anchor correction，不能只在推理时放宽。
- 当前预计最优主线是 absolute-time 音频编码器 + 稳定曲可屏蔽节拍相位 + 软节奏规划头 + 稀疏自回归事件解码器 + 可选参考谱 cross-attention + 预算式约束 + 多候选重排。
