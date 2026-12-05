# 供应链中断恢复：配对推理压力测试

模型、提示、计算器和解码预算保持冻结；新建自有合成压力测试，不扩展 ORQA，不使用隐藏答案做反馈。每对共享初始模型，仅通知关键语义不同。开发 24 条/12 对，测试 120 条/60 对。

| 模型 | 方法 | 首次正确 | 最终正确 | 整对正确 | 保护组件保持 | 参考方案可行 |
|---|---|---:|---:|---:|---:|---:|
| base | direct | 48/120 | 48/120 | 17/60 | 115/120 | 83/120 |
| base | calculator | 112/120 | 112/120 | 52/60 | 120/120 | 114/120 |
| round3 | direct | 47/120 | 47/120 | 16/60 | 120/120 | 90/120 |
| round3 | calculator | 101/120 | 115/120 | 55/60 | 120/120 | 115/120 |

## 按通知推理类型

| 模型/方法 | 类型 | 最终正确 |
|---|---|---:|
| base/direct | by_vs_to | 4/20 |
| base/direct | combined_scope | 2/20 |
| base/direct | delay_replacement | 20/20 |
| base/direct | revision | 3/20 |
| base/direct | varying_limits | 6/20 |
| base/direct | withdrawal | 13/20 |
| base/calculator | by_vs_to | 12/20 |
| base/calculator | combined_scope | 20/20 |
| base/calculator | delay_replacement | 20/20 |
| base/calculator | revision | 20/20 |
| base/calculator | varying_limits | 20/20 |
| base/calculator | withdrawal | 20/20 |
| round3/direct | by_vs_to | 4/20 |
| round3/direct | combined_scope | 3/20 |
| round3/direct | delay_replacement | 20/20 |
| round3/direct | revision | 3/20 |
| round3/direct | varying_limits | 5/20 |
| round3/direct | withdrawal | 12/20 |
| round3/calculator | by_vs_to | 15/20 |
| round3/calculator | combined_scope | 20/20 |
| round3/calculator | delay_replacement | 20/20 |
| round3/calculator | revision | 20/20 |
| round3/calculator | varying_limits | 20/20 |
| round3/calculator | withdrawal | 20/20 |

## 统计与决策成本

- base：calculator 相对 direct 净增 53.33 个百分点，按层重采样 pair 的区间 [45.83, 60.00]；改善 65，退步 1。
- round3：calculator 相对 direct 净增 56.67 个百分点，按层重采样 pair 的区间 [49.17, 63.33]；改善 68，退步 0。
- base/direct：仅可行方案的平均相对成本差 0.005611983965244782，分母 83/120。不可行方案不混入成本平均。
- base/calculator：仅可行方案的平均相对成本差 0.0，分母 114/120。不可行方案不混入成本平均。
- round3/direct：仅可行方案的平均相对成本差 0.008000434652851865，分母 90/120。不可行方案不混入成本平均。
- round3/calculator：仅可行方案的平均相对成本差 0.0，分母 115/120。不可行方案不混入成本平均。

## 解释边界与复现

可执行不代表通知语义正确；目标值相同也不代表修改相同。组件保持按参考影响范围评价，只是离线指标，不是已部署的语义验证器。参考模型从隐藏语义参数独立构建；这些参数不进入模型或反馈。
六层有限模板、两个冻结模型、单个训练种子；pair 聚类仍不能证明跨行业泛化。模型含无限高价应急采购及期末积压归零，不能把期末零缺货当成新方法产生的韧性收益。这是单次六周重新规划，不是滚动仿真。
CPU 核验：`python -m experiment.recovery_stress_report`。从零 GPU 生成：在不含现有 `results/recovery_stress_v1` 的独立副本运行 `python -m experiment.recovery_stress_run`。不会重新训练权重；保留原始数据与哈希。
