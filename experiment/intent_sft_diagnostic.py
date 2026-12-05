"""Post-selection historical stress diagnostic, never a new blind test."""
import argparse
import hashlib
import json
from pathlib import Path
from .io import read_jsonl,write_json,digest
from . import optimization_v2_run as engine

ROOT=Path('results/intent_sft_v1/historical_diagnostic')
DATA='data/recovery_stress_v1/test.jsonl'


def report():
    from .optimization_v2_run import event_score
    assert json.loads((ROOT/'status.json').read_text())['state']=='completed'
    meta=json.loads((ROOT/'run.json').read_text());cases=read_jsonl(DATA)
    assert digest(cases)==meta['data_sha256']
    rows=read_jsonl(ROOT/'selected/predictions.jsonl');assert [r['id'] for r in rows]==[c['id'] for c in cases]
    for c,r in zip(cases,rows):
        for i,a in enumerate(r['attempts']):
            score,_,_=event_score(c,a['raw'],'calculator')
            assert score==(r['first_score'] if i==0 else r['final_score'])
    first=sum(r['first_score']['correct'] for r in rows);final=sum(r['final_score']['correct'] for r in rows)
    motivated=[r for r in rows if r['id'] in {'recovery-stress-test-by_vs_to-000-v1','recovery-stress-test-by_vs_to-001-v1','recovery-stress-test-by_vs_to-004-v1','recovery-stress-test-by_vs_to-008-v1','recovery-stress-test-by_vs_to-009-v1'}]
    result={'kind':'historical_seen_task_diagnostic_not_primary','selected_arm':meta['selected_arm'],'n':len(rows),
        'first_correct':first,'final_correct':final,'prior_five_known_errors_now_correct':sum(r['final_score']['correct'] for r in motivated),
        'known_error_n':len(motivated),'verified':True,'used_for_selection':False}
    write_json(ROOT/'verified_summary.json',result)
    (ROOT/'REPORT.md').write_text(f"# 历史压力测试诊断\n\n开发集预选模型：{meta['selected_arm']}。首次 {first}/120，最终 {final}/120；此前已知五条 TO/BY 错误中，本次正确 {result['prior_five_known_errors_now_correct']}/5。\n\n旧压力测试曾用于错误分析与本轮数据设计，因此本结果只是历史诊断，不能充当新保留测试，不用于选择模型或追加训练。主结果仍为本轮新测试的四模型完整对照。\n",encoding='utf-8')
    print(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--report',action='store_true');args=p.parse_args()
    if args.report:report();return
    if (ROOT/'status.json').exists():raise FileExistsError('Preserve historical diagnostic.')
    selection=json.loads(Path('results/intent_sft_v1/selection.json').read_text());assert not selection['used_test']
    adapter=selection['adapter'];cases=read_jsonl(DATA);config=json.loads(Path('configs/strong_prompt.json').read_text())
    write_json(ROOT/'run.json',{'kind':'historical_diagnostic_not_blind','selected_arm':selection['selected_arm'],
        'adapter':adapter,'adapter_sha256':hashlib.sha256((Path(adapter)/'adapter_model.safetensors').read_bytes()).hexdigest(),
        'data_path':DATA,'data_sha256':digest(cases),'used_for_selection':False})
    write_json(ROOT/'status.json',{'state':'running'})
    from .model import load
    from .batch_inference import generate_batch
    import torch
    torch.manual_seed(7506);model,tokenizer=load(config['model_id'],config['revision'],config['quantized'],adapter)
    engine.ROOT=ROOT
    engine.event_run(model,tokenizer,cases,'calculator','selected',generate_batch)
    write_json(ROOT/'status.json',{'state':'completed'})


if __name__=='__main__':main()
