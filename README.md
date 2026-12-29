# RSI-AutoTuner · 在新任务上检验调参经验

本仓库配套《深度学习》课程的最小闭环实验。在 Fashion-MNIST 上用 DeepSeek Flash 选择一个超参数改动，用 PyTorch 真实训练，再把表现和反思写回下一轮。优化对象是调参智能体可以读取的经验，搜索空间与评分方式固定。程序按组固定模型标识和调用参数，不训练语言模型。

[交互回放](REPLAY.html)　·　[技术报告](REPORT.md)　·　[实验方案](PROTOCOL.md)　·　[格式故障和恢复](AMENDMENT.md)　·　[论文及作者代码核对](evidence/README.md)　·　[逐轮结果](results/trials.csv)　·　[逐种子结果](results/scores.csv)

在每个任务五次评估的条件下，CNN 来源与 MLP 来源相对空库的五轮平均最佳验证准确率提高了 0.550 和 0.561 个百分点。两组的留出准确率也超过了随机搜索的期望。只用来源经验选好第一个动作即可获得大部分收益，未观察到持续回读本地修订带来稳定增益。这里比较的是相同目标预算，每种来源另用 28 次训练。

## 最短演示

解压提交包后，双击 `REPLAY.html` 即可离线查看结果、回放任意一轮、对照模型原话并阅读报告。在逐轮回放中选择 4107 号案例，可直接看到同一动作的旧失败记录与后续提案理由之间的矛盾。

也可以在仓库根目录打开终端。以下命令只用 Python 标准库，无需下载数据、联网或配置密钥。建议 Python 3.9.19。Windows 若显示乱码，可先执行 `$env:PYTHONUTF8 = "1"`。

```powershell
python -S demo.py
python -S demo.py --seed 4103 --group cold
python -S demo.py --seed 4103 --group same
python -S demo.py --seed 4103 --group cross
python -S demo.py --seed 4107 --group cross
```

演示按当前轮次重新构造提案和反思的输入。只有与归档请求相符时才返回对应的真实模型回答。每次选择后只交回一个已存训练曲线，重新计算反馈与经验更新。默认回放 4101 号任务的 CNN 经验组。一次共同起点加四次选参，构成最小闭环。完整实验额外安排多种子、对照和独立留出，用来检验这个闭环到底改善了什么。

### 查验和重算

```powershell
python -S -m unittest discover -s tests
python -S verify.py
python -S analyze.py --out scratch-tables
python -S evidence/replay_legacy.py
python -S evidence/check_profile.py
```

测试包含对报告三张数值表的逐格核算。`verify.py` 检查运行代码与方案哈希、事件顺序、预留费用、每轮请求、决策及反思、全部训练曲线的结构、优胜配置、随机路径概率和留出权重文件的 SHA-256。它使用已归档的曲线，不执行训练。最后两个命令单独检验旧版策略是否匹配原记录、经验排序是否等价于独立计算。输出目录必须为新路径，既有实验不会被覆盖。

## 使用真实图像复核

实测使用 Python 3.9.19、PyTorch 2.8.0、CPU 和每个训练进程 4 线程。完整回放要保证依赖版本和硬件兼容。跨平台浮点误差可能改变后续提示，程序遇到不一致会报告并停止。

```powershell
python -m pip install -r requirements.txt
python demo.py --train --download --seed 4101 --group same
python verify.py --weights
python evidence/check_splits.py
python figures.py --out scratch-figures
```

第一条训练命令重新初始化并实际训练五个 CNN，核对所有 epoch 曲线和决策。`--weights` 按旧划分重建训练、验证及独立留出索引，加载已锁定的权重，重新计算所有留出准确率和损失。`evidence/check_splits.py` 只解压训练集标签，重建已记录的旧划分和新实验的各个用途池，并统计种子间重叠。图表使用 Pillow 和中文字体。字体缺失时可把环境变量 `RSI_FONT` 和 `RSI_FONT_BOLD` 指向本机的中文字体文件。

`--download` 只允许取得 [Fashion-MNIST 官方训练归档](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion)并核对压缩包校验值。仓库不含图像。已有归档时，在 `data/` 放入 `train-images-idx3-ubyte.gz` 和 `train-labels-idx1-ubyte.gz`，或用 `--data` 指向其他缓存目录。所有 V4 入口都不加载官方测试集。最后的 10,000 张留出图像来自官方训练池中此前实验记录未覆盖的样本。

### 全量无付费重训

```powershell
python runner.py --replay run --out my-run-replay --jobs 2
python -S verify.py --run my-run-replay
python -S compare_replay.py --replay my-run-replay
```

该命令只回放已经记录的语言模型输出，重新训练全部 380 个唯一配置和种子组合，做完选择后再补齐目标验证表并评估已锁定的优胜者。没有数据缓存时另加 `--download`。仅补齐表格时使用多个进程，资源紧张可设 `--jobs 1`。完整运行比五轮演示耗时得多。比较内容覆盖曲线、模型权重、经验库、逐组优胜者和留出结果，运行耗时与时间戳自然会不同。回放记录里的 token 和费用来自历史请求，本地重放的新增 API 费用为零。[完整复训记录](results/reproduction.json)可与 `compare_replay.py` 输出逐项对照。`compare_replay.py` 读取的重训目录需要保存全部 324 份目标权重。归档的正式目录只保留锁定清单中的权重，已足够独立复算留出。

## 查看实现和原始证据

| 要看什么 | 入口 |
|---|---|
| 从数据到一次训练 | [划分与档位](design.py)、[训练缓存及独立评价](bench.py)、[模型和训练循环](training.py) |
| 经验如何总结及修订 | [learner.py](learner.py) 中的 profile、study、revise 和 context |
| 谁选下一组参数 | [loop.py](loop.py) 中的 branch。模型必须从 options 选择，程序只核验合法性。优先序不强制执行 |
| 经验是否真的进入下一次决策 | [经验版本](run/banks.json)、[预先记录的提案](run/plans.jsonl)、[请求与回答](run/requests.jsonl)中的 prior 和 local |
| 生成了反思，执行器会不会读 | [第一个任务的五组记录](run/runs/4101.json)。same 与 frozen 共享首次选择，后者从第三轮起不读取新写的本地修订 |
| 模型实际看到了哪些反思 | [逐次核查](audit_memory.py)、[回读和动作汇总](results/feedback.json)。按实际请求核对来源、本地状态、反思文字和仍可尝试的暂缓动作。模型原话只作记录 |
| 与旧版和随机对照的比较 | [原版策略](policy.py)、[精确枚举](controls.py)、[枚举结果](run/controls.json) |
| 调参数据、锁定点和最终评价 | [完整验证表](run/table.json)、[获选配置](run/selected.json)、[单步对照](run/probes.json)、[锁定清单](run/lock.json)、[留出结果](run/evaluation.json)、[事件顺序](run/events.jsonl) |
| 统计量的计算 | [analyze.py](analyze.py)、[汇总](results/summary.json)、[配对差](results/paired.csv)、[首次提案对照](results/first.csv) |

三位编号依次为学习率、Dropout、权重衰减的档位，0、1、2 分别代表低、中、高。第 1 轮为 111。每个目标任务有 2,000 张验证图像，原始表中的 correct 和搜索曲线以正确张数记录。留出为 10,000 张。CSV 中的准确率为百分数，差值为百分点。CSV 用表格软件打开时请将编号列设为文本，以保留开头的零。模型写出的自由文本可能包含误判，判断方向应使用程序核实的正确数。

归档中的 `SHA256SUMS.txt` 覆盖本次提交的文件，自身除外。解压或克隆后可用 `python -S verify.py --manifest` 核对整包内容。ZIP 和 Git bundle 内容一致。选择 Git 方式时，可在下载目录执行 `git clone RSI-AutoTuner-V4.bundle RSI-study`，再进入 `RSI-study`。

旧版四个依赖文件保留了开发时的离线策略和提示。正式旧版对照直接调用 `policy.StudyAgent`。新版的 `learner.plan` 也使用真实模型，没有采用 `agent.LocalAgent` 的预设优先级。

## 另起独立的付费实验

复核本次结果无需执行本节。只有显式指定 `--live` 才会读密钥并向 DeepSeek 发送请求。可使用用户环境变量 `DEEPSEEK_API_KEY` 或在 Windows 凭据管理器预先设置通用凭据 `RSI-AutoTuner/DeepSeek`。不要将密钥写入代码、命令行、聊天或压缩包。

```powershell
python runner.py --live --data data --out my-run-live
```

发送的内容限于任务说明、训练统计、配置、历史与经验。每个独立启动的实验使用自己的预留账本，**额度不会跨多个全新目录自动合并**。不要同时启动多个付费副本。独立重跑时须先核对[当时的官方价格](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)。当前设置对未命中输入和输出分别按每百万 2、8 元预留，使用 9 元硬停止线和 660 次尝试上限。价格变化、账户的其他请求不在程序控制范围内。远端模型即使设置温度为零也可能输出不同结果。

网络中断后先核对已有账本和设置，再用 `--live --resume-from my-run-live --out my-run-resumed` 延续该账本。恢复会检查代码、数据及已有回答，已结束的实验不能续跑。格式校验连续失败达到上限，或前缀不完整时应保留现场诊断。不要更换输出目录从头重复付费。首次正式运行发生的一次格式故障已单独归档，未接受的四个回答完整计费。
