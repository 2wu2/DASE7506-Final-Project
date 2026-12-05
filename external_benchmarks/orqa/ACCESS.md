# ORQA：评测来源与获取

作者仓库：https://github.com/nl4opt/ORQA

论文：Evaluating LLM Reasoning in the Operations Research Domain with ORQA，AAAI 2025。

固定提交：`793beee5d9bd8083a1c5eb6fc567ed088801e5fe`。逐文件哈希见 `source_manifest.json`。官方测试 1468 条，验证 45 条，答案为从零开始的选项索引；当前测试中有 142 个不同的 CONTEXT 文本。

仅使用 CONTEXT、QUESTION、OPTIONS 生成零样本提示，隐藏 TARGET_ANSWER 及 REASONING。按官方标签评分，不根据模型结果改标签或删除题目；公开基准仍可能有歧义或预训练污染。

在全新仓库中运行 `python -m experiment.orqa_download`，从固定提交恢复文件并校验。当前提交未发现明确 LICENSE，不将这些第三方原文件自动加入公开 GitHub；提供获取程序不等于重新授权数据。需要发布原文件时另行核实作者条款。当地研究副本保留原始数据，未作训练。
