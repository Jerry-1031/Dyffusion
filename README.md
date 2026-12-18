# Dyffusion

> **项目已停止维护。** 后续写谱工作已转到 [Jerry-1031/dynode-mcp](https://github.com/Jerry-1031/dynode-mcp)。

Dyffusion 是一个从音乐生成 Dynamix / Dynamite 三面谱的研究项目。它先从音频中预测音符出现的时间，再决定音符落在哪一面、用什么类型、放在哪里、占多宽，最后导出游戏使用的 XML 谱面。

## 从一张谱看最后的实验

在三面谱里，同一时刻落在同一面的两个音符，即使中心位置不同，也可能因为宽度而重叠。最后一轮实验（v20）在训练时加入了对音符间重叠的约束。

以 [Emptiness](outputs/training/phase15_v20_geometry_interactions/emptiness.xml) 为例，两个版本生成的谱面有这些差别。

| 同面音符对的重叠比例 | v18 | v20 |
| --- | ---: | ---: |
| 同一时刻出现 | 23.1% | 11.2% |
| 500 ms 内连续出现的同类 Tap 或 Hold | 41.7% | 18.5% |

这是[单曲对照](outputs/training/phase15_v20_geometry_interactions/emptiness_v18_v20_geometry.json)。五张 v20 样谱都通过了 XML 语义检查，实际手感仍缺少试玩验证。可以在[最终实验报告](outputs/training/phase15_v20_geometry_interactions/)里查看五首曲目的数据、生成参数和谱面。

## 参考项目结论

固定四轨谱可以用四条时间线记录按键。Dynamix 的同一面上，同一时刻却可能出现多个音符，每个音符都有独立的位置和宽度。即使知道这一面何时有音符，也还要决定有几个、各放在哪里。基于这个差异，Dyffusion 采用稀疏事件序列，先规划节奏，再逐个生成音符。

以下是项目调研时对八个参考项目的取舍。表中也包括当时考虑过、尚未实现的方向，详细记录见[研究笔记第 7 节](docs/research.md#7-参考项目结论)。

| 参考项目 | 值得借鉴的做法 | 用到三面谱时的取舍 |
| --- | --- | --- |
| [Mapperatorinator](https://github.com/OliBomby/Mapperatorinator) | 用音频编码器和自回归解码器生成稀疏事件。长曲分窗时保留上下文，还可参考同曲其他难度。 | 作为主要架构参考。按三面谱重建事件词表、输出层和解码约束，另行处理位置、宽度与长条。 |
| [GOCT](https://github.com/stet-stet/goct_ismir2023) | 每拍分成 48 格，四拍对应 192 帧，音频和谱面共用一套时间网格。 | 适合节拍稳定的歌曲。遇到缺少变速信息的曲目，固定 BPM 网格会偏离实际节拍，后期实验改用绝对毫秒时间轴。 |
| [CM3P](https://github.com/OliBomby/CM3P) | 通过遮盖谱面事件和对比谱面与元数据来预训练编码器。 | 可用于相似谱检索、候选评分和训练集近邻检查。迁移前需要适配三面谱的事件表示。 |
| [Mug-Diffusion](https://github.com/Keytoyze/Mug-Diffusion) | 用 YAML 定义条件，为缺失值单独编码，训练时随机隐藏部分条件。 | 借鉴条件组织方式。固定 4K 的稠密张量难以同时表达连续位置、宽度、同刻多键和零时长 Hold。 |
| [osu-dreamer](https://github.com/jaswon/osu-dreamer) | 分离风格向量，跨窗口交换风格信息以维持全曲一致性，也可生成多个候选。 | 适合研究风格控制。固定通道难以容纳同面同刻的多个独立事件，也难以精确控制物量和键型比例。 |
| [DoDoDual](https://github.com/dodobird1/dododual) | 将采音检测和排列生成拆成两个阶段。 | 调研时项目注明模型和推理脚本尚不可用，因此只参考任务拆分方式。 |
| [dodosu-gen](https://github.com/dodobird1/dodosu-gen) | 以约 10.7 ms 的音频帧预测 4K 音符起点，借助阈值调节密度。 | 可以作为采音基线。它只标记 Hold 起点，完整长条还需要预测时值。 |
| [BeatLearning](https://github.com/sedthh/BeatLearning) | 预测当前事件时参考后续音频，并辅助预测曲速。 | 每 100 ms 分组，时间精度为 10 ms，每轨每组最多两个事件。这个上限会限制密集段落的表达，因此仅作对照。 |

## 归档导航

- [研究笔记](docs/research.md)记录了谱面格式、数据清洗、模型设计和前 14 个阶段的取舍。[后期设想](docs/ideas.md)整理了尚未验证的方向。
- [阶段报告与评估](outputs/training/)保留了各轮实验的结果，包括[为什么音符会挤在中央](outputs/training/phase14_geometry_sampling_report.md)。
- [训练记录](outputs/runs/)按实验分目录保存。解压 metrics.jsonl.gz 后，每行是一条 JSON 记录。[数据统计](outputs/processed/)保留了预处理和校验结果。
- [数据准备](work/)、[模型与解码器](src/dyffusion/)、[训练和生成脚本](scripts/)、[实验配置](configs/)以及[测试](tests/)可供查阅。

## 在本地检查样谱

使用 Python 3.11 或更高版本，在仓库根目录运行以下命令即可检查一张样谱，只需 Python 标准库。

~~~sh
python scripts/validate_generated_xml.py outputs/training/phase15_v20_geometry_interactions/emptiness.xml
~~~

如需运行测试，在独立的 Python 环境中安装依赖。

~~~sh
python -m pip install -e . pytest openpyxl -r work/tempo_map_inference/requirements.txt
python -m pytest -q tests work/tempo_map_inference
~~~

仓库不包含原始音频、训练谱面集、特征缓存或模型权重，无法直接生成新谱。历史配置和报告保留了原实验环境的盘符与路径，部分中间文件仅在文档中提及。
