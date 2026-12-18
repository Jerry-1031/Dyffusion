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

## 归档导航

- [研究笔记](docs/research.md)记录了谱面格式、数据清洗、模型设计和前 14 个阶段的取舍。[后期设想](docs/ideas.md)整理了尚未验证的方向。
- [阶段报告与评估](outputs/training/)保留了各轮实验的结果，包括[为什么音符会挤在中央](outputs/training/phase14_geometry_sampling_report.md)。
- [训练记录](outputs/runs/)按实验分目录保存。解压 metrics.jsonl.gz 后，每行是一条 JSON 记录。[数据统计](outputs/processed/)保留了预处理和校验结果。
- [数据准备](work/)、[模型与解码器](src/dyffusion/)、[训练和生成脚本](scripts/)、[实验配置](configs/)以及[测试](tests/)可供查阅。

## 在本地检查样谱

使用 Python 3.11 或更高版本，在仓库根目录运行以下命令即可检查一张样谱，无需模型权重。

~~~sh
python -m pip install openpyxl
python scripts/validate_generated_xml.py outputs/training/phase15_v20_geometry_interactions/emptiness.xml
~~~

如需运行测试，在独立的 Python 环境中安装依赖。

~~~sh
python -m pip install -e . pytest openpyxl -r work/tempo_map_inference/requirements.txt
python -m pytest -q tests work/tempo_map_inference
~~~

仓库不包含原始音频、训练谱面集、特征缓存或模型权重，无法直接生成新谱。历史配置和报告保留了原实验环境的盘符与路径，部分中间文件仅在文档中提及。
