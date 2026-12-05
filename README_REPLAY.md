# Coffee 评测接口审计：CPU 复现包

本包用于重放已经保存的模型输出，不需要显卡、模型权重、API 密钥或模型下载。
先阅读 `results/external_coffee_replay_v2/SUMMARY.md`。这是一项事后敏感性分析，
不能当作修正接口后重新运行完整交互流程的成绩。

在解压后的 DASE7506_Experiment 目录中执行：

```bash
python -m venv .venv-replay
# Linux/macOS: source .venv-replay/bin/activate
# Windows PowerShell: .venv-replay\Scripts\Activate.ps1
python -m pip install -r requirements-replay.txt
python -m pytest -q
python -m experiment.coffee_replay --output results/external_coffee_replay_v2_reproduced
```

Python 3.11 或以上。已有输出目录会被拒绝，不会覆盖原始证据。检查新目录的
results.csv、error_categories.csv、error_transitions.csv 和 raw_output_patterns.csv。
所有四组都包含 273 道官方 coffee 题。脚本保留原 safeguard 判定，不按答案挑选
输出；原修复回答仍基于旧反馈，因此分别报告首轮、原末次和首个可执行保存回答。

随附资料：

- experiment/、tests/：实现与测试。完整源码包含其他实验模块，但本流程不调用它们的 GPU 训练入口。
- results/external_coffee_v1/：原始模型输出、原评分及运行配置，保持原样。
- results/external_coffee_replay_v2/：本次重评分、错误分类、冻结规则与哈希。
- external_benchmarks/：官方固定版本资料、标准答案、许可证与来源。
- data/：其他项目测试所需的自行构建样本；本重放不将其用于训练。

数据仅用于评估；尤其不要使用 OptiGuide 仓库材料训练模型。引用和原许可文件
在 external_benchmarks 中保留。原始文件应保持解压后的字节内容，以便通过哈希核验。
