# 从原始论文和作者源码到本实验

下列页码按 PDF 文件页序计。只核对与本实验有关的位置。可以逐项检查相同做法、为课程实验作的改动，以及结论不能覆盖的范围。论文全文和上游仓库不随提交包分发。

## 1　同一次改动为何要保留正负两面的记录

Zhao 等的 [ExpeL 原文第 4–5 页](https://arxiv.org/pdf/2308.10144v3#page=4)从同一任务的成败对照中提炼经验，再将其用于其他任务。[作者程序](https://github.com/LeapLabTHU/ExpeL/blob/e41ec9a24823e7b560c561ab191441b56d9bcefc/agent/expel.py#L303-L317)把旧经验放入下一次总结请求，解析操作后更新。论文采用新增、编辑、赞成和反对四种操作。[代码第 721–743 行](https://github.com/LeapLabTHU/ExpeL/blob/e41ec9a24823e7b560c561ab191441b56d9bcefc/agent/expel.py#L721-L743)中，作者依次处理 REMOVE、AGREE、EDIT、ADD。新增条目从 2 起步，赞成和编辑增加权重，负面意见可能导致删除。

本实验在 [study、revise、context](../learner.py) 中采用“旧经验与新观察共同进入总结，按同一个动作修订”的做法。来源总结每次更新一条全局建议和一条边界。按参数名和明确起止档位定位的是统计记录及本地修订，每个动作在下一步展示累积票和最近一次意见。程序依据实际验证正确数之差计票。模型给出反思和建议，并在下一次提案中选择合法配置。来源与目标分别保留正、平、负票，单次失利不会删除旧经验。目标负票多于正票时标为暂缓。观察到的反例仍留在下一步输入中。自然语言总结、统计证据与学习率等搜索参数是三种不同的信息。

可以对照[来源库的四次更新](../run/banks.json)与[实际请求](../run/requests.jsonl)中的 previous、latest_pp、prior、local。来源总结请求中的 previous 表示上一版文字，latest_pp 表示这批相对中心的变化。目标提案中的 prior 和 local 分别对应冻结的来源库和本任务产生的观察。目标反思也有 previous 字段，指同一动作的前次本地记录。同一个参数从低档跨到高档，不会被误算作从中档到高档的重复验证。其他参数不同的时候仍属于近似复测。

## 2　怎样用旧实验决定值得复测的方向

Salinas 和 Erickson 的 [TabRepo 论文第 6–8 页](https://raw.githubusercontent.com/mlresearch/v256/main/assets/salinas24a/salinas24a.pdf#page=7)描述了如何逐项选择互补的配置。正文用多任务平均误差说明目标。[作者选择函数](https://github.com/autogluon/tabarena/blob/3785b6f7a7853d992627cf97908081d54d908bd3/tabrepo/portfolio/zeroshot_selection.py#L12-L28)按行对输入值升序排秩，逐次选截断后平均名次最小的列，用该列更新每行的名次上限。[作者基线](https://github.com/autogluon/tabarena/blob/3785b6f7a7853d992627cf97908081d54d908bd3/scripts/baseline_comparison/baselines.py#L481-L486)先按任务对误差降序排秩并填补缺失值。[调用入口](https://github.com/autogluon/tabarena/blob/3785b6f7a7853d992627cf97908081d54d908bd3/scripts/baseline_comparison/baselines.py#L417-L452)排除目标数据集，将选定来源的名次取负并转置后传给选择函数。本实验有完整的七点记录，无需填补。原文研究的是表格任务。这里的四批来源样本来自同一图像数据集，不能视作四个独立数据集。

首先用[作者测试用例](https://github.com/autogluon/tabarena/blob/3785b6f7a7853d992627cf97908081d54d908bd3/tst/test_zeroshot_configs.py#L6-L13)中的矩阵和两条断言运行了固定提交的原选择函数，未运行上游完整测试套件。[检查结果](upstream_tests.json)包括一个会影响实现的边界。单行误差按 0.3、0.2、0.1 排列时，原函数会选择下标 2 再选 0，第二项没有新收益。旧排名列仍在比较，平局时的选择与列顺序有关。一个任务的第一名已经选中，再加候选不可能改善那一行的最佳排名。

随后用固定提交的两个原文件重跑了上面的 [test_zeroshot_configs 测试函数](https://github.com/autogluon/tabarena/blob/3785b6f7a7853d992627cf97908081d54d908bd3/tst/test_zeroshot_configs.py#L6-L13)，两条断言均通过。还把本实验 56 个真实训练结果按架构排成两个 4 行 7 列的矩阵，每格为 2,000 张验证图像中的错分数。以中心 111 为第一列、请求最多七项，作者原函数对 CNN 返回 211、111，对 MLP 返回 211、121、111。[核验记录](upstream_real.json)保存输入、输出、版本和两份文件按 LF 换行的 SHA-256。此处直接测试选择函数，未运行上游的完整基准或其缺失值处理和乱序流程。

如需复核，在单独的 Python 3.12 环境使用 NumPy 2.3.5 和 pandas 3.0.1，准备上述固定提交的原选择函数和原测试文件，在本仓库运行 `python evidence/check_upstream.py 路径/zeroshot_selection.py 路径/test_zeroshot_configs.py`。[核验程序](check_upstream.py)只在两个文件均与记录的摘要相符时执行，不需要下载上游完整数据。常规回放和统计均无需这两个依赖。

为适配本题，[profile](../learner.py) 对验证准确率按从高到低排序，并列取平均名次，以已训练的中心为初始选择。每次追加能最大幅度改善各行当前最佳名次之和的项，最大增益为零就结束。对应同一批输入，本实验在中心之外分别建议 211 和 211、121。代码同时保留有符号的得分差和失败次数。某个动作可能只在一个来源任务上有补益，即使平均分下降也可能被列入优先序。因此，主实验把排序当作模型可以质疑的建议。另用[首步固定、其余随机](../loop.py)衡量只采用排序的表现。

实际的[来源库](../run/banks.json)里有一个例子。MLP 将 Dropout 从 0.2 调至 0.4，四批里只有一批提高，三批下降，平均变化为 −0.15 个百分点，仍排在第二。将它加入已含中心和较高学习率的组合，前三批的最佳名次都没变，第四批则从第 4 名提高到第 1 名。两种架构的第一项均为将学习率从 0.001 改为 0.003，编号 211。由此产生的两种固定第一步随机策略分布完全相同，只能视作一条对照。

[独立核验程序](check_profile.py)逐个候选重算整个组合能拿到的名次，不复用被检验的逐行截断实现。[输出](rank_checks.json)覆盖 25,659 组有效矩阵和 10 个无效输入，包括 7! 种单行排列、并列和正负证据冲突。运行 `python -S evidence/check_profile.py` 可复查。成绩表上的排名正确性与调优是否获益是两个问题。

## 3　怎样检验反思和记忆的作用

Shinn 等的 [Reflexion 会议版第 4 页算法 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/1b44b878bb782e6954cd888628510e90-Paper-Conference.pdf#page=4)分开执行、评估与反思。[HotpotQA 代码](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/hotpotqa_runs/agents.py#L106-L118)区分上次轨迹、语言反思及其组合。[ALFWorld 的写入开关](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/alfworld_runs/main.py#L100-L104)控制是否[在失败后追加意见](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/alfworld_runs/generate_reflections.py#L29-L45)。[执行器读取](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/alfworld_runs/alfworld_trial.py#L112-L125)也受记忆开关控制。

在 [branch](../loop.py) 中，same 和 frozen 共享起点、第一项选择及其结果。分叉后各自继续读取配置得分历史，均会生成反思，只有 same 把本地修订带回下一次请求。这样可以检验更新整套经验状态的附加价值。该对照同时改变了统计记录、状态及反思文字。要单独评价文字总结，首步另有 numeric 对照，但仅覆盖来源总结和第一次决策。ExpeL [第 9–10 页](https://arxiv.org/pdf/2308.10144v3#page=9)也报告额外反思文本可能使表现变差，不能预设反思一定有利。

## 4　共同起点、搜索历史和旧版复查

[OPRO 第 4 页](https://arxiv.org/pdf/2309.03409v3#page=4)和[作者函数](https://github.com/google-deepmind/opro/blob/a76bdce2cbf6d4a0d1e570a6fcfe17be9c2abdd7/opro/optimization/opt_utils.py#L52-L87)提供按得分排序的历史。V4 每次提案只能看到此前 1 至 4 轮已完成的记录，未对得分分桶。全部五轮保存在本地日志。[LLAMBO 第 9 页](https://proceedings.iclr.cc/paper_files/paper/2024/file/84b8d9fcb4e262fcd429544697e1e720-Paper-Conference.pdf#page=9)给各方法相同的五个随机初始点。[作者循环](https://github.com/tennisonliu/LLAMBO/blob/196fe237f60a3d3a2fa53cbf8f474ec20a01dd57/llambo/llambo.py#L141-L194)把候选生成、选中一项、真实评估和追加数据分开。本实验共用一个起点，只枚举有限候选，未使用贝叶斯代理模型。未重跑上述论文的大型实验。

旧版 V3 的空库 B 组是一个保留原提示、原候选顺序和原更新逻辑的系统对照。包内 [v3](v3/settings.json) 保留原 B 组对应历史和账本的相关行，使用原请求编号。另有一份[旧版问题核查表](v3/diagnosis.json)，从原提案及请求提取候选编号、实际选择和迁移可见性。旧版 MLP、空库 CNN 和迁移 CNN 共 36 次选择中，高档学习率始终可选，实际选择 0 次。迁移组的 12 次提案均未见 MLP 记录，逐次汇总有 28 条次仅限来源模型、20 条次已停用，同一条目会被多次计入。

[回放程序](replay_legacy.py)确认四个策略文件与旧运行时记录的哈希相同，将旧训练曲线交给新版入口重新执行。[核验记录](legacy_checks.json)中的 26 份请求、12 份提案和 12 次写回均匹配，包含两次格式纠正。原账本哈希对应原版完整文件，节选版只核对实际使用的输入和输出。运行 `python -S evidence/replay_legacy.py` 可核验。旧版在新种子上的调用重新计费，没有套用旧回答。

## 原 PDF 版本核对

| 论文 | 核读页 | 文件 SHA-256 |
|---|---|---|
| TabRepo，AutoML 2024 | 6–8 | `1f9465ef4691f56ca6d0ca69adebd89459e7eb970f4dbe7926ce85c4c5d7ee2f` |
| ExpeL，arXiv v3 | 4–5、7–10 | `01e533d81fb4a5f91797c073a9b1929acbaa64da45a592b26563ca7d135024f3` |
| Reflexion，NeurIPS 2023 | 4、5、7 | `efba04cd48b779131fc4c3c58ae49e8523ded534f9225a7c57c7bdad0823803d` |
| OPRO，arXiv v3 | 4、16 | `61c8493c964f6d4436f69ae63ff52d3a91540708e9387615f3a8f034bab081c0` |
| LLAMBO，ICLR 2024 | 9、23 | `5ef7f9b231107edc91a94475458998efaa96ed0da163bcbfe10edc3d2f28d094` |

## 数据使用范围

[历史索引记录](index_log.json)按相同的分层划分去重，保存种子、每个架构的训练数和验证数、本地留出数、索引摘要和文件出现次数。三个正式种子及开发配置合计 14 份记录，含 7 种不同划分。它只反映可追溯的索引文件。用 `python evidence/check_splits.py` 可从官方训练标签重建每一份索引，复核[各用途池和同用途抽样的重叠量](splits.json)。旧记录中没有的图像，仍属于同一数据集。

[准备成本的追加核算](COST_CHECK.md)只用已锁定数据。其目的和适用范围与主比较不同。
