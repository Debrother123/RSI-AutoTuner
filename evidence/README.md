# 论文方法与开源实现

本实验参考了五项研究。以下按实现环节说明原方法、代码位置和本实验的改动。页码按所列版本的 PDF 文件页序计算，源码链接均指向固定提交。

## 1　ExpeL 与经验更新

Zhao 等的 [ExpeL 原文第 4–5 页](https://arxiv.org/pdf/2308.10144v3#page=4)从同一任务的成败对照中提炼经验，再将其用于其他任务。[作者程序](https://github.com/LeapLabTHU/ExpeL/blob/e41ec9a24823e7b560c561ab191441b56d9bcefc/agent/expel.py#L303-L317)把旧经验放入下一次总结请求，解析操作后更新。论文采用新增、编辑、赞成和反对四种操作。[代码第 721–743 行](https://github.com/LeapLabTHU/ExpeL/blob/e41ec9a24823e7b560c561ab191441b56d9bcefc/agent/expel.py#L721-L743)中，作者依次处理 REMOVE、AGREE、EDIT、ADD。新增条目从 2 起步，赞成和编辑增加权重，负面意见可能导致删除。

本实验通过 [study、revise 和 context](../learner.py) 更新经验并构造模型输入。每批来源训练结束后，模型更新一条总体建议并说明适用条件。程序根据验证集上正确分类数的变化，分别统计来源任务和目标任务中每项调整的成功、持平和失败次数。模型负责解释结果并选择下一项配置。若当前任务中失败次数多于成功次数，程序将该调整标为“暂缓”，保留原建议和反例供下一轮参考。

[经验库](../run/banks.json)保存了每种架构的四版总结。[模型请求](../run/requests.jsonl)中的字段按用途区分。来源总结中的 `previous` 是上一版建议，`latest_pp` 是本批各配置相对中心的准确率变化。目标提案中的 `prior` 和 `local` 分别记录来源经验和当前任务的观察。目标反思中的 `previous` 指同一种调整在本任务中的上次记录。程序用参数名和起止档位区分调整，例如从低档调到高档和从中档调到高档分别计数。其余参数不同时，同一调整只能视为近似复测。

## 2　TabRepo 与候选配置排序

Salinas 和 Erickson 的 [TabRepo 论文第 6–8 页](https://raw.githubusercontent.com/mlresearch/v256/main/assets/salinas24a/salinas24a.pdf#page=7)描述了如何逐项选择互补的配置。正文用多任务平均误差说明目标。[作者选择函数](https://github.com/autogluon/tabarena/blob/3785b6f7a7853d992627cf97908081d54d908bd3/tabrepo/portfolio/zeroshot_selection.py#L12-L28)逐行按输入值从小到大排名，逐次选截断后平均名次最小的列，用该列更新每行的名次上限。[作者基线](https://github.com/autogluon/tabarena/blob/3785b6f7a7853d992627cf97908081d54d908bd3/scripts/baseline_comparison/baselines.py#L481-L486)先在每个任务内按误差降序排名并填补缺失值。[调用入口](https://github.com/autogluon/tabarena/blob/3785b6f7a7853d992627cf97908081d54d908bd3/scripts/baseline_comparison/baselines.py#L417-L452)排除目标数据集，将选定来源的名次取负并转置后传给选择函数。本实验的七个配置都有实测值，无需填补。TabRepo 比较多个表格数据集，本实验的四批来源样本均出自同一图像数据集。

用[作者测试用例](https://github.com/autogluon/tabarena/blob/3785b6f7a7853d992627cf97908081d54d908bd3/tst/test_zeroshot_configs.py#L6-L13)中的矩阵和两条断言检验原选择函数时，发现一种[边界情况](upstream_tests.json)。单行误差按 0.3、0.2、0.1 排列时，原函数会选择下标 2 再选 0，第二项没有新收益。此时唯一任务的最佳配置已经入选，其余候选无法改善名次。平局时的选择取决于列顺序。

在固定提交的原始文件上运行 [test_zeroshot_configs 测试函数](https://github.com/autogluon/tabarena/blob/3785b6f7a7853d992627cf97908081d54d908bd3/tst/test_zeroshot_configs.py#L6-L13)，两条断言均通过。将本实验 56 次训练的结果按架构排成两个 4 行 7 列的矩阵，每格为 2,000 张验证图像中的错分数。以中心 111 为第一列、请求最多七项，作者原函数对 CNN 返回 211、111，对 MLP 返回 211、121、111。[核验记录](upstream_real.json)保存输入、输出、版本和两份文件按 LF 换行的 SHA-256。此处直接测试选择函数，未运行上游的完整基准或其缺失值处理和乱序流程。

如需复核，在单独的 Python 3.12 环境使用 NumPy 2.3.5 和 pandas 3.0.1，准备上述固定提交的原选择函数和原测试文件，在本仓库运行 `python evidence/check_upstream.py 路径/zeroshot_selection.py 路径/test_zeroshot_configs.py`。[核验程序](check_upstream.py)只在两个文件均与记录的摘要相符时执行，不需要下载上游完整数据。常规回放和统计均无需这两个依赖。

本实验的 [profile](../learner.py) 按验证准确率从高到低排名，并列取平均名次。由于中心配置已经训练过，程序先记录它在每一批中的名次。逐个考察其余候选，选取能使各批最佳名次之和下降最多的一项，直到没有候选能进一步改善排名。对于上述矩阵，CNN 只追加 211，MLP 依次追加 211 和 121。模型同时看到排序、准确率变化与失败次数，可自行选择其他配置。[首次按排序选择、随后随机搜索的对照](../loop.py)用于估计首次推荐对最终结果的贡献。

[MLP 来源实验](../run/banks.json)中，Dropout 从 0.2 调至 0.4 后，四批中有一批准确率提高、三批下降，平均变化为 −0.15 个百分点。这项调整仍排在第二位。加入该配置后，前三批的最佳名次保持不变，第四批则从第 4 名升至第 1 名。两种架构的第一项建议都是将学习率从 0.001 提高至 0.003，即配置 211。因此，两种采用首次推荐的随机策略有相同的结果分布，报告只列一行。

[独立核验程序](check_profile.py)直接计算加入每个候选后整个组合的最佳名次，与逐行更新名次上限的实现进行比较。[测试结果](rank_checks.json)涵盖 25,659 组有效矩阵和 10 个无效输入，包括 7! 种单行排列、并列名次和不同任务结果相反的情形。可用 `python -S evidence/check_profile.py` 复查。排序对调参效果的影响另由实验对照评估。

## 3　Reflexion 与本地经验的消融实验

Shinn 等的 [Reflexion 会议版第 4 页算法 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/1b44b878bb782e6954cd888628510e90-Paper-Conference.pdf#page=4)分开执行、评估与反思。[HotpotQA 代码](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/hotpotqa_runs/agents.py#L106-L118)区分上次轨迹、语言反思及其组合。[ALFWorld 的写入开关](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/alfworld_runs/main.py#L100-L104)控制是否[在失败后追加意见](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/alfworld_runs/generate_reflections.py#L29-L45)。[执行器读取](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/alfworld_runs/alfworld_trial.py#L112-L125)也受记忆开关控制。

[branch](../loop.py) 中的 `same` 和 `frozen` 共享前两轮的配置和训练结果。从第三轮起，两组都能读取历史成绩并生成反思，只有 `same` 在下次请求中加入本地修订。两组的差异包括统计记录、建议状态和反思文字，因而这项比较衡量的是三者的共同作用。首次选参另设 `numeric` 对照，移除来源经验中的文字总结。该对照只考察首次选择。ExpeL [第 9–10 页](https://arxiv.org/pdf/2308.10144v3#page=9)也记录了增加反思文字后表现下降的情形。

## 4　OPRO、LLAMBO 与旧版策略对照

[OPRO 第 4 页](https://arxiv.org/pdf/2309.03409v3#page=4)和[作者函数](https://github.com/google-deepmind/opro/blob/a76bdce2cbf6d4a0d1e570a6fcfe17be9c2abdd7/opro/optimization/opt_utils.py#L52-L87)提供按得分排序的历史。V4 每次提案只能看到此前 1 至 4 轮已完成的记录，未对得分分桶。全部五轮保存在本地日志。[LLAMBO 第 9 页](https://proceedings.iclr.cc/paper_files/paper/2024/file/84b8d9fcb4e262fcd429544697e1e720-Paper-Conference.pdf#page=9)给各方法相同的五个随机初始点。[作者循环](https://github.com/tennisonliu/LLAMBO/blob/196fe237f60a3d3a2fa53cbf8f474ec20a01dd57/llambo/llambo.py#L141-L194)把候选生成、选中一项、真实评估和追加数据分开。本实验各组共用一个起点，直接枚举有限候选。实现中未使用贝叶斯代理模型，也未复现两篇论文的完整基准实验。

旧版对照沿用 V3 空库 B 组的提示、候选顺序和经验更新规则。[旧版记录](v3/settings.json)保留了相应的实验历史、请求编号和日志节选。[旧版决策统计](v3/diagnosis.json)显示，MLP、空库 CNN 和迁移 CNN 三组的 36 次选择中，高档学习率每次都可选，但模型一次也没有选择。迁移组的 12 次提案均未收到 MLP 经验。按请求累计，经验因仅适用于来源架构被排除 28 次，因已停用被排除 20 次。同一条经验可能在多轮中被排除。

[回放程序](replay_legacy.py)先核对四个策略文件的哈希值，再用旧版训练曲线重建决策。[核验结果](legacy_checks.json)中 26 份请求、12 份提案和 12 次经验更新均与旧版一致，包含两次格式纠正。原日志的哈希对应完整文件，节选部分按实际输入和输出比对。运行 `python -S evidence/replay_legacy.py` 可复查。正式对照在新种子下重新调用了模型。

## 论文版本与页码

| 论文 | 核读页 | 文件 SHA-256 |
|---|---|---|
| TabRepo，AutoML 2024 | 6–8 | `1f9465ef4691f56ca6d0ca69adebd89459e7eb970f4dbe7926ce85c4c5d7ee2f` |
| ExpeL，arXiv v3 | 4–5、7–10 | `01e533d81fb4a5f91797c073a9b1929acbaa64da45a592b26563ca7d135024f3` |
| Reflexion，NeurIPS 2023 | 4、5、7 | `efba04cd48b779131fc4c3c58ae49e8523ded534f9225a7c57c7bdad0823803d` |
| OPRO，arXiv v3 | 4、16 | `61c8493c964f6d4436f69ae63ff52d3a91540708e9387615f3a8f034bab081c0` |
| LLAMBO，ICLR 2024 | 9、23 | `5ef7f9b231107edc91a94475458998efaa96ed0da163bcbfe10edc3d2f28d094` |

## 数据使用范围

[历史索引记录](index_log.json)按分层划分去重，记录了随机种子、各架构使用的样本数、索引摘要和重复次数。三个正式种子与开发配置合计 14 份记录，覆盖 7 种不同划分。运行 `python evidence/check_splits.py` 可用官方训练集标签重建各次划分，复核[各样本池与任务之间的重叠情况](splits.json)。留出图像没有出现在这些历史记录中，但仍来自同一数据集。

[来源训练成本分析](COST_CHECK.md)使用已确定的配置和评估结果，比较训练次数相同时各方法的最终表现。
