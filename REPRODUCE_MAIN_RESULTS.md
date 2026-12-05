# 主要结果复现入口

所有命令从项目根目录运行。现有原始结果不可覆盖；需要重新生成时创建独立项目副本，并在复制时省略相应的结果目录。不要删除原始证据来腾出输出路径。

## CPU 核验已保存的主要结果

使用 Python 3.12/3.13 建立独立环境，安装固定依赖：

```bash
python -m venv .venv-replay
# Linux: source .venv-replay/bin/activate
# Windows PowerShell: .venv-replay/Scripts/Activate.ps1
python -m pip install -r requirements-replay.txt
python -m pytest -q
python -m experiment.intent_sft_report
python -m experiment.intent_sft_diagnostic --report
python -m experiment.recovery_stress_report
python -m experiment.transfer_report --reexecute-coffee
```

前三个报告命令分别核验事件意图微调、已查看旧测试的诊断、供应链压力测试。最后一个报告同时核对最新公开coffee对照与措辞审计，并独立重执行新coffee唯一输出。上述过程无需PyTorch/GPU/API；它重评分保存的模型输出，不等同于重新生成LLM回答。历史诊断不能替代新测试。

报告、原始输出、数据哈希、源文件哈希、checkpoint哈希及选择记录均在各results子目录。CPU独立环境的实际解析依赖版本另见 `results/clean_cpu_reproduction/requirements-resolved.txt`。

## 用已提供的冻结权重重新生成

已实测环境为RTX5090 32GB、Python3.12、PyTorch2.8.0+cu128、CUDA12.8。其余依赖：

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-external-solver.txt
python -m experiment.download --config configs/strong_prompt.json --output models/qwen7b_verified
```

基础模型约15GB，固定为Qwen2.5-Coder-7B-Instruct的指定revision；下载程序校验官方文件哈希。完整基础模型不包含在项目压缩包中。

Linux设置：

```bash
export EXPERIMENT_MODEL_PATH="$PWD/models/qwen7b_verified"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUTF8=1
```

PowerShell对应：

```powershell
$env:EXPERIMENT_MODEL_PATH=(Resolve-Path 'models/qwen7b_verified').Path
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:PYTHONUTF8='1'
```

保留项目包提供的round3、intent_ordinary与intent_paired冻结checkpoint。在没有 `results/transfer_audit_v1` 的独立副本中运行：

```bash
python -m experiment.transfer_pipeline --fresh-baselines
python -m experiment.transfer_report --reexecute-coffee
```

这会重新生成四模型措辞结果，以及四模型×两个接口的完整coffee结果。不加 `--fresh-baselines` 时，复用已核验的历史base/round3 coffee输出以节省计算。该流程没有训练、模型筛选或测试后改提示。

## 从头重做本轮事件意图训练

另建独立副本，省略 `results/intent_sft_v1` 及三个 `checkpoints/intent_*_seed7506` 目录，保留旧round3作为对照。固定数据已提供，无须重新生成：

```bash
python -m experiment.intent_sft_pipeline
python -m experiment.intent_sft_report
```

流程含两步smoke、两个独立最终训练、四组开发评测、开发选择与四组测试。smoke不接续为正式模型。硬件/内核不同可能导致权重和贪心输出变化，应保留新环境与新哈希；冻结权重的transfer入口核验的是本报告提供的确切checkpoint，不会悄悄接受另一组权重。

## 解释结果时的限制

- 普通/配对SFT比较的是采样配方，没有对比损失，也未逐句逐参数严格匹配。
- 新措辞审计共60个初始模型、120个语义实例、240个输入，不是240个独立场景。
- coffee仅一个底层模型、七个宏观题组。Python对照是受限OptiGuide提示移植，不是完整原版复现；不能与原论文GPT-4、题组全对AC直接排名。
- ORQA作为辅助历史检查保留，不用于本轮训练或供应链恢复主结论。
- 公开仓库发布时，需提供实际checkpoint下载地址或Git LFS；`.gitignore`排除大权重不表示可以不提供。ORQA作者原文件的获取与条款见其ACCESS.md。

## Agent replay

```bash
python -m experiment.agent
```

This replays the selected frozen model responses on240 already evaluated inputs. Expect218 correct updates,217 proposals,20 clarification actions and3 abstentions. There are zero new LLM calls. See AGENT_REPORT.md for controller scope; this is not a fresh online agent experiment.
