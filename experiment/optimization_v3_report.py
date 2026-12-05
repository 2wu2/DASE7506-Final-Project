"""Same scoring/replay as v2, with the validation-fixed letter parser."""
import hashlib
import json
from pathlib import Path
from . import optimization_v2_report as report
from . import orqa_v2


def main():
    root=Path('results/optimization_v3')
    plan=json.loads((root/'plan.json').read_text())
    for name,sha in plan['reused_unchanged_event_files_sha256'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,name
    report.ROOT=root;report.orqa=orqa_v2
    report.main()
    p=root/'REPORT.md';text=p.read_text(encoding='utf-8')
    text=text.replace('experiment.optimization_v2_report','experiment.optimization_v3_report').replace('experiment.optimization_v2_run','experiment.optimization_v3_run')
    text+='\n## 验证阶段修订记录\n\nv2 在 ORQA 验证集有 10 条“字母. 选项文字”被严格单字母解析器拒绝，35/45 可解析，按门槛停止，未生成正式测试回答。v3 仅据验证集扩展显式首位选项标签解析；模型、提示和测试标签不变。原始 v2 结果保留。基础模型四个 event 运行完全复用并核验哈希，未根据这些测试结果调整方法。\n'
    if not plan['reused_unchanged_event_files_sha256']:
        text=text.replace('基础模型四个 event 运行完全复用并核验哈希，未根据这些测试结果调整方法。','本次为从零生成复现，不复用历史事件运行。')
    text+='\n从零重新生成全部主要结果：在独立项目副本中不放入已有 `results/optimization_v3`，运行 `python -m experiment.optimization_v3_fresh`。这不依赖旧版是否恰好触发格式门槛；不必重复旧失败。不同硬件/依赖版本的贪心输出可能不同，应保存新环境和原始结果。\n'
    p.write_text(text,encoding='utf-8')


if __name__=='__main__':main()
