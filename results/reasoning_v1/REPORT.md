# LLM + Reasoning 冻结对照结果

四个条件：直接输出、直接输出+反馈、计算记录、计算记录+反馈。每个模型测试集均为相同的 120 个新合成实例；无/有反馈共享首次输出。开发集没有用于挑选方案。结果已由 CPU 对原始输出重新评分。

| 模型 | 输出 | 反馈 | 正确/120 | 修复成功 | 修复损害 | 输出 token |
|---|---|---|---:|---:|---:|---:|
| base | direct | False | 87/120 | 0 | 0 | 9438 |
| base | direct | True | 87/120 | 0 | 0 | 9778 |
| base | records | False | 50/120 | 0 | 0 | 34672 |
| base | records | True | 51/120 | 1 | 0 | 55763 |
| round3 | direct | False | 94/120 | 0 | 0 | 4732 |
| round3 | direct | True | 94/120 | 0 | 0 | 4858 |
| round3 | records | False | 40/120 | 0 | 0 | 12191 |
| round3 | records | True | 73/120 | 33 | 0 | 23182 |

## 配对比较

| 对照 | 增幅（百分点） | 95% 区间 | 改善/退步 | 精确检验 p |
|---|---:|---|---|---:|
| test_base_direct_no_feedback → test_base_records_no_feedback | -30.83 | [-38.33, -23.33] | 4/41 | 9.33e-09 |
| test_base_direct_feedback → test_base_records_feedback | -30.00 | [-37.50, -22.50] | 5/41 | 4.41e-08 |
| test_base_direct_no_feedback → test_base_direct_feedback | 0.00 | [0.00, 0.00] | 0/0 | 1 |
| test_base_records_no_feedback → test_base_records_feedback | 0.83 | [0.00, 2.50] | 1/0 | 1 |
| test_round3_direct_no_feedback → test_round3_records_no_feedback | -45.00 | [-53.33, -37.48] | 4/58 | 2.59e-13 |
| test_round3_direct_feedback → test_round3_records_feedback | -17.50 | [-25.00, -10.00] | 5/26 | 0.000192 |
| test_round3_direct_no_feedback → test_round3_direct_feedback | 0.00 | [0.00, 0.00] | 0/0 | 1 |
| test_round3_records_no_feedback → test_round3_records_feedback | 27.50 | [23.33, 30.83] | 33/0 | 2.33e-10 |

## 解释边界

显式计算记录是模型生成的可检查中间结果，不是模型内部推理的忠实读出。工具只检查旧值、算术、原文片段及与修改的一致性，不读取隐藏标签，也不能保证百分比理解正确。记录条件的反馈增加了可检查信息，不能将差异全部归因于“思考”。
本实验在查看历史错误后设计，使用新的合成实例，仍共享有限事件类型与模板。区间按层重采样实例，不能解释为跨任务泛化区间。多个比较未校正，均属探索性；单次训练种子、单次推理运行，不应选择性报告显著结果。
生成时间是批次时间分摊后的总和，不是请求延迟。共享首次生成的两个分支的成本是各自独立部署的估计，不能相加作为实验真实总 GPU 时间。
