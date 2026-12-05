> Historical preparation log. Coffee experiments are now completed; current results: results/transfer_audit_v1/REPORT.md. Other backed-up benchmarks are not all evaluated.

# 外部评测数据备份与 OptiGuide 对比方案

本目录保存官方固定版本的外部评测材料。仅备份和核验了数据，尚未在这些题目上运行我们的方法或 OptiGuide。原始文件未修改；模型输入索引与答案索引分开保存。

## 已备份内容

| 来源 | 数据 | 数量 | 用途 |
|---|---|---:|---|
| Microsoft OptiGuide | coffee | 273 | 咖啡供应网络的 what-if 修改 |
| Microsoft OptiGuide | diet | 238 | 配餐优化的 what-if 修改 |
| Microsoft OptiGuide | facility | 165 | 设施选址的 what-if 修改 |
| Microsoft OptiGuide | netflow | 202 | 网络流的 what-if 修改 |
| Microsoft OptiGuide | tsp | 292 | 路径优化的 what-if 修改 |
| Microsoft OptiGuide | workforce1 | 249 | 人员排班的 what-if 修改 |
| ORLM / IndustryOR | IndustryOR 官方 test | 100 | 通用优化建模的外部迁移评测 |

OptiGuide 共 1,419 条问题，包含改写和参数变体；其 `raw_question_hash` 对应 33 个宏问题族。这不是 1,419 个独立业务场景。分组统计、抽样或进一步划分开发/测试时，应考虑应用和宏问题族，不能把相似改写当成独立证据。TSP 原始数据没有 TYPE 标签，索引保留 null，未自行补造。

IndustryOR 官方仅提供 100 题 test，并没有另一个官方 validation。现阶段将两套外部材料整体保留为未调参的外部评测池，不把它们用于训练或根据答案改提示词；开发继续使用自行构建的开发集。若以后从公开基准另划开发集，必须事先公布题号和规则，并将剩余题目冻结，明确说明这是我们的划分。

## 目录与完整性

- `manifest.json`：原始下载链接、固定版本、每个文件的 SHA-256、文件大小和数量。
- `optiguide/upstream/`：官方问答、宏模板、coffee 模型、框架代码和下载工具，以及许可证和 README。
- `optiguide/evaluation_inputs.jsonl`：问题、应用、宏问题族、原始位置；无目标代码或标准答案。
- `optiguide/references_DO_NOT_PROMPT.jsonl`：标准执行结果和标准修改代码，不能放入模型提示。
- `industryor/upstream/`：官方 IndustryOR.json 和数据卡。
- `industryor/evaluation_inputs.jsonl`：100 题的问题与难度。
- `industryor/references_DO_NOT_PROMPT.jsonl`：官方数值答案，不能放入模型提示。
- `orlm_reference/upstream/`：ORLM 官方评估程序、README、依赖说明与许可证，作为复现参考，尚未安装或执行。

离线核验：

```bash
python -m experiment.external_data
```

在新位置从官方固定版本重建备份：

```bash
python -m experiment.external_data --download --root external_benchmarks
```

## 数据使用边界

OptiGuide 官方 README 明确允许评估，但禁止将仓库内容用于训练模型。因此本目录不进入 SFT、数据增强或候选筛选训练流程。官方 README 和许可原文已一并保存。IndustryOR 数据卡标注 CC-BY-NC-4.0；论文引用并非替代许可证，研究使用和再分发应保留来源及许可说明。ORLM 代码的 Apache-2.0 不能替代 IndustryOR 数据本身的许可。

本项目已有训练入口只接受 train- 前缀的实例，不应为外部数据添加该前缀，也不应通过其他入口将答案转入训练集。公开基准有可能已出现在预训练语料中，所以“本项目未用于微调”不等于能证明底座模型从未见过它。

## 应如何与 OptiGuide 比较

需要比较，但当前 `adapted_structured` 不是原版 OptiGuide。现有 JSON 接口只覆盖六周采购模型里的容量和到货更新，不能直接处理 coffee、设施选址或完整 IndustryOR 建模。下载数据不意味着这些外部题目已经可由现有评测器处理。

建议先以 coffee 273 题开展外部增量建模对照，再扩展 netflow 和 facility；固定支持范围后才查看系统成绩。对暂不支持的题型明确记为不支持/失败，不能根据成绩事后删题。若只做固定子集，应公布所有题号、选择规则及覆盖率，不能称为全基准成绩。

推荐的主对照：

1. 相同 Qwen2.5-Coder-7B-Instruct + 原版 OptiGuide 流程。
2. 相同 Qwen2.5-Coder-7B-Instruct + 我们的结构化修改与验证流程。
3. 我们的微调 Qwen + 同一结构化流程，用于区分框架变化与权重变化。
4. 去掉检查或反馈的消融，用于验证对应组件的作用。

原版 OptiGuide 接入本地 Qwen 所需的接口适配必须记录；不能将其写成原论文 GPT-4 配置的逐项复现。若只有移植流程而未执行官方实现，应称为“OptiGuide-style baseline”。如额外使用 GPT-4 等模型，作为跨模型结果单列，不用于单独归因框架收益。

所有系统使用相同原始题目、应用代码、求解器版本、时间限制、解码预算及可比较的反馈轮数，并额外记录 LLM 调用数和生成 token 数；OptiGuide 的 safeguard 调用也计入成本。最终记录：可执行率、求解成功率、与标准结果匹配率、支持覆盖率、修复成功数、耗时及生成预算。对无解状态与数值结果分别评价，容差事先固定。数值相同不能证明数学模型语义完全相同，若新增语义检查应另行说明其覆盖范围。

同题/同底座的重新运行结果可以作直接比较。原论文已有数字只能作为附带注明模型、数据版本与评估差异的参考，不能直接与我们自建数据上的正确率比较。

IndustryOR 是从自然语言完整构建优化模型的任务，区别于已有模型上的中断增量修改。它可作为额外迁移实验；若要使用，需新增完整建模接口和统一执行环境，不能把现有 JSON 输出直接拿来评分。官方 ORLM 评估器以 COPT 执行结果为基础，其数值比较实现包含取整和容差；沿用或修改时必须明确，不能默认为与我们的严格模型检查等价。

## 已完成的 coffee 求解环境核验

官方 coffee_pyomo.py 的模型已接入 Pyomo 6.9.5 / HiGHS 1.12.0。执行
`python -m experiment.coffee_reference` 可重新核验 273 条已发布标准修改。
Gurobi 风格 addConstr 表达式通过桥接加入 Pyomo ConstraintList，数据修改
在模型组件构建前应用。全部 273 条结果与发布答案一致，其中 266 条最优、
7 条不可行。原始模型的最优值为 2470。结果保存在
`results/external_coffee_reference/summary.json`。

这不是大模型成绩，也不是原版 OptiGuide 完整复现。未执行模型生成的 Python。
外部环境的可选依赖见 `requirements-external-solver.txt`。这些标准答案仅用于
检查求解/转换实现，没有用来微调或选择模型提示词。后续全部对照必须明确使用
的是 HiGHS 移植环境；需要原版 Gurobi 环境对照时仍需单独配置和验证。

## 当前尚未完成的执行准备

- 官方仓库直接提供 coffee 的 Gurobi/Pyomo 模型；另外五个应用需通过官方 download.py 获取 Gurobi 示例并按工具变换。此备份未下载这五份第三方应用，也未运行该工具。
- 官方工具指向 Gurobi 10.0 示例。后续需固定对应版本并重跑标准修改代码，确认结果与发布答案一致，避免当前文档/示例变化造成假差异。
- 原版 OptiGuide 依赖 AutoGen、执行环境和求解器；现有项目环境尚未验证该完整链路。运行生成的 Python 代码需要隔离的执行环境。
- 求解器许可、旧版依赖兼容性和本地 Qwen 接口尚需核验；不将安装成功等同于正式复现成功。
- 当前没有任何本项目方法在这两套外部基准上的成绩，不能在论文中填入推测结果。

## 官方来源

- OptiGuide：https://github.com/microsoft/OptiGuide/tree/main/what-if
- OptiGuide 论文：https://arxiv.org/abs/2307.03875
- IndustryOR 数据：https://huggingface.co/datasets/CardinalOperations/IndustryOR
- ORLM 代码：https://github.com/Cardinal-Operations/ORLM
- ORLM 论文：https://arxiv.org/abs/2405.17743
