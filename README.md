# RSI-AutoTuner · 历史经验对神经网络调参的影响

《深度学习》课程实验。给定相同的初始配置和四次调参机会，智能体能否利用过去的训练结果，更早找到合适的超参数？在多层感知机（MLP）上积累的经验，换到卷积神经网络（CNN）上还适用吗？

实验使用 Fashion-MNIST。每轮由 DeepSeek Flash 选择一项超参数改动并预测效果，PyTorch 从头训练分类模型。程序根据验证准确率的变化更新记录，模型据此修订下一轮建议。跨轮保留的是调参经验，语言模型的权重保持不变。

[技术报告](REPORT.md) · [实验设计与运行记录](docs/EXPERIMENT.md) · [论文与开源实现](evidence/README.md) · [逐轮记录](results/trials.csv) · [各任务得分](results/scores.csv)

## 主要结果

12 个 CNN 任务各评估 5 个配置。AvgBest 取每轮截至当时的最佳验证准确率，再对五轮求平均。留出准确率衡量最终选出的模型在未参与调参的图像上的表现。

| 方法 | AvgBest | 留出准确率 |
|---|---:|---:|
| 同约束随机搜索（期望） | 87.172% | 87.266% |
| 无历史经验 | 87.313% | 87.443% |
| CNN 经验 | 87.863% | 87.927% |
| MLP 经验 | 87.873% | 87.813% |
| 冻结 CNN 经验 | 87.893% | 87.907% |

两种经验组在全部 12 个任务中都先把学习率从 0.001 提高到 0.003，空库组只在 5 个任务中这样做。仅根据历史经验决定第一次调整、随后随机搜索，AvgBest 就达到 87.837%。大部分收益来自这次选择。与冻结组相比，逐轮读取新修订的经验没有带来稳定的额外收益。

每种历史经验需要另外训练 28 次。[等训练次数的比较](evidence/COST_CHECK.md)将这部分成本也计入总数。

## 快速开始

下载并解压仓库，或用 Git 克隆到本地。双击 [REPLAY.html](REPLAY.html) 可离线查看图表、实验过程和技术报告。在“逐轮回放”中选择 4107 号任务的 MLP 经验组，对比第 3 轮和第 5 轮，就能看到模型如何处理一次失败的调整。

也可以在仓库根目录运行命令行演示。以下命令只用 Python 标准库，无需数据集和 API 密钥。实验环境为 Python 3.9.19。Windows 终端出现乱码时可先执行 `$env:PYTHONUTF8 = "1"`。

```powershell
python -S demo.py
python -S demo.py --seed 4103 --group cold
python -S demo.py --seed 4103 --group same
python -S demo.py --seed 4103 --group cross
python -S demo.py --seed 4107 --group cross
```

默认演示 4101 号任务的 CNN 经验组。程序逐轮重建模型输入，匹配归档请求后读取对应回答。每轮只读取所选配置的训练曲线，再根据曲线计算反馈并更新经验。

### 结果验证与统计分析

```powershell
python -S -m unittest discover -s tests
python -S verify.py --manifest
python -S analyze.py --out scratch-tables
python -S evidence/replay_legacy.py
python -S evidence/check_profile.py
```

- 单元测试包括对报告中三张结果表的逐格复算。
- `verify.py` 检查实验方案、运行代码和事件顺序，重建各轮决策，核对请求用量、训练曲线、随机路径概率和模型权重摘要。`--manifest` 另按 [SHA256SUMS.txt](SHA256SUMS.txt) 校验仓库文件。
- `analyze.py` 从实验记录重新生成统计表。`--out` 需指定尚不存在的目录。
- 最后两条命令分别回放旧版策略，并用独立算法检查来源配置的排序。

## 模型训练与评估

原实验在 CPU 上运行，每个训练进程使用 4 个线程。复现环境为 Python 3.9.19 和 PyTorch 2.8.0。不同平台的浮点运算可能略有差异。如果训练结果导致后续请求与记录不符，回放会报告差异并停止。

```powershell
python -m pip install -r requirements.txt
python demo.py --train --download --seed 4101 --group same
python verify.py --weights
python evidence/check_splits.py
python figures.py --out scratch-figures
```

`--train` 从头训练该任务的 5 个 CNN，逐轮核对训练曲线和调参决策。`--weights` 加载已保存的权重，重新计算留出集上的准确率与损失。`check_splits.py` 从训练集标签重建样本划分，统计各任务的样本重叠。绘图使用 Pillow，中文字体可通过环境变量 `RSI_FONT` 和 `RSI_FONT_BOLD` 指定。

`--download` 下载并校验 [Fashion-MNIST 官方训练集](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion)。已有数据时，可将 `train-images-idx3-ubyte.gz` 和 `train-labels-idx1-ubyte.gz` 放入 `data/`，或用 `--data` 指定缓存目录。实验从早期划分未用过的训练图像中抽取 10,000 张作为留出集，未使用官方测试集。

### 完整实验复现

```powershell
python runner.py --replay run --out my-run-replay --jobs 2
python -S verify.py --run my-run-replay
python -S compare_replay.py --replay my-run-replay
```

`--replay run` 使用已保存的 DeepSeek 回答，重新完成 380 次训练，无需调用 API。首次下载数据可加 `--download`。`--jobs` 只控制补全验证结果时的进程数，内存有限时可设为 1。

`compare_replay.py` 比较训练曲线、模型权重、经验库、各组选择及留出结果，忽略时间戳和运行耗时。运行比较前请保留复现目录中的全部 324 份目标模型权重。仓库中的 148 份权重用于复算留出结果。原实验的比较结果见[复训记录](results/reproduction.json)。

## 项目结构与实验记录

| 内容 | 文件 |
|---|---|
| 样本划分与超参数配置 | [design.py](design.py) |
| 网络训练、缓存与评估 | [training.py](training.py)、[bench.py](bench.py) |
| 历史经验的生成与修订 | [learner.py](learner.py) 中的 `profile`、`study`、`revise` 和 `context` |
| 超参数选择 | [loop.py](loop.py) 中的 `branch`。模型从候选集合中选择，程序检查配置是否合法 |
| 经验版本与模型输入 | [经验库](run/banks.json)、[训练前的提案](run/plans.jsonl)、[请求与回答](run/requests.jsonl) |
| 冻结组对照 | [4101 号任务](run/runs/4101.json) 中 `same` 与 `frozen` 共享前两轮，从第 3 轮起只有 `same` 读取本地修订 |
| 反馈与后续选择 | [audit_memory.py](audit_memory.py)、[反馈统计](results/feedback.json) |
| 旧版策略与随机搜索 | [policy.py](policy.py)、[controls.py](controls.py)、[随机路径统计](run/controls.json) |
| 配置选择和最终评估 | [验证表](run/table.json)、[各组选择](run/selected.json)、[首次选参对照](run/probes.json)、[评估清单](run/lock.json)、[留出结果](run/evaluation.json)、[事件记录](run/events.jsonl) |
| 统计分析 | [analyze.py](analyze.py)、[汇总结果](results/summary.json)、[配对差值](results/paired.csv)、[首次选择](results/first.csv) |

配置编号的三位数字依次表示学习率、Dropout 和权重衰减。0、1、2 分别对应低、中、高档，初始配置为 `111`。用表格软件打开 CSV 时，将编号列设为文本可保留开头的零。原始记录中的 `correct` 为分类正确的图像数，验证集和留出集分别有 2,000 和 10,000 张图像。CSV 中准确率的单位为 %，差值的单位为百分点。

旧版对照调用 `policy.StudyAgent`，新版通过 `learner.plan` 请求模型选参。仓库保留了早期开发使用的 `agent.LocalAgent`，正式实验未使用它的预设顺序。

## 使用 DeepSeek API 运行新实验

在线运行需要准备好训练集并配置环境变量 `DEEPSEEK_API_KEY`。Windows 安装 pywin32 后也支持从凭据管理器读取通用凭据 `RSI-AutoTuner/DeepSeek`。

```powershell
python runner.py --live --data data --out my-run-live
```

`--live` 会将任务说明、候选配置、训练统计和历史经验发送给 DeepSeek，按 [API 价格](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)计费。每次实验最多发送 660 次请求，重试也计入总数。程序按实验时的费率预估费用，如果下一次请求会使累计预估费用超过 9 元，就停止发送。各次独立运行分别计数，实际费用以服务商账单为准。

中断后可从原目录恢复，继续使用已有的请求记录和费用统计。恢复结果写入新目录。

```powershell
python runner.py --live --data data --resume-from my-run-live --out my-run-resumed
```

程序会检查原运行的设置、数据和请求记录。已完成的实验不能续跑。即使温度设为零，重新调用在线模型也可能得到不同的调参结果。
