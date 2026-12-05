"""Independently re-score raw reasoning outputs and report the frozen design."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from .io import read_jsonl, write_json, write_jsonl, digest
from .reasoning import evaluate, feedback, decode


def paired(a,b):
    assert [r['id'] for r in a]==[r['id'] for r in b]
    x=np.array([int(y['final_score']['correct'])-int(z['final_score']['correct']) for z,y in zip(a,b)])
    wins=int((x>0).sum());losses=int((x<0).sum());discordant=wins+losses
    p=min(1.,2*sum(math.comb(discordant,k) for k in range(min(wins,losses)+1))/2**discordant) if discordant else 1.
    rng=np.random.default_rng(75062026);samples=np.zeros(5000)
    for s in sorted({r['stratum'] for r in a}):
        indices=np.array([i for i,r in enumerate(a) if r['stratum']==s])
        samples+=x[rng.choice(indices,(5000,len(indices)),replace=True)].sum(axis=1)
    return {'n':len(a),'improved':wins,'regressed':losses,'accuracy_difference':float(x.mean()),
            'stratified_instance_bootstrap_ci95':(np.quantile(samples/len(a),[.025,.975])).tolist(),
            'mcnemar_exact_two_sided_p':p,
            'limitation':'Synthetic within-generator instances, not unseen tasks; multiple exploratory comparisons, no multiplicity adjustment.'}


def main():
    root=Path('results/reasoning_v1');out=root/'tables'
    assert json.loads((root/'status.json').read_text(encoding='utf-8'))['state']=='completed'
    plan=json.loads((root/'plan.json').read_text(encoding='utf-8'))
    for name,expected in plan['source_sha256'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected,name
    results={};table=[];errors=[];verification={'verified':True,'new_llm_calls':0,'raw_attempts_rescored':0,'shared_first_outputs_verified':True}
    for split in ['dev','test']:
        cases=read_jsonl(f'data/reasoning_v1/{split}.jsonl');assert digest(cases)==plan['dataset_sha256'][split]
        for model in ['base','round3']:
            for style in ['direct','records']:
                for enabled in [False,True]:
                    name=f'{split}_{model}_{style}_'+('feedback' if enabled else 'no_feedback')
                    rows=read_jsonl(root/name/'predictions.jsonl');assert [r['id'] for r in rows]==[c['id'] for c in cases]
                    summary=json.loads((root/name/'summary.json').read_text(encoding='utf-8'))
                    for c,r in zip(cases,rows):
                        assert r['feedback']==feedback(c,r['attempts'][0]['raw'],style)
                        for index,attempt in enumerate(r['attempts']):
                            fresh=evaluate(c,attempt['raw'],style);archived=r['first_score'] if index==0 else r['final_score']
                            assert fresh==archived,(name,r['id'],index)
                            verification['raw_attempts_rescored']+=1
                        assert r['final_score']==evaluate(c,r['attempts'][-1]['raw'],style)
                        assert len(r['attempts'])==(2 if enabled and r['feedback'] is not None else 1)
                        if not r['final_score']['correct']:
                            labels=[]
                            try:
                                patch=decode(c,r['attempts'][-1]['raw'],style);expected=c['reference']
                                if patch['status']!=expected['status']:labels.append('status')
                                for field,key,value in [('capacity_updates',lambda z:(z['supplier'],z['week']),'capacity'),('shipment_updates',lambda z:z['shipment_id'],'arrival_week')]:
                                    pred={key(z):z[value] for z in patch[field]};truth={key(z):z[value] for z in expected[field]}
                                    if set(pred)!=set(truth):labels.append(field+'_scope')
                                    if any(pred[k]!=truth[k] for k in set(pred)&set(truth)):labels.append(field+'_value')
                            except (ValueError,KeyError,TypeError):labels=['format_or_schema']
                            errors.append({'run':name,'id':r['id'],'stratum':c['stratum'],'notice':c['notice'],
                                'reference':c['reference'],'raw':r['attempts'][-1]['raw'],'labels':labels,
                                'first_feedback':r['feedback'],'score':r['final_score']})
                    correct=sum(r['final_score']['correct'] for r in rows);assert abs(correct/len(rows)-summary['update_accuracy'])<1e-12
                    result={'run':name,'split':split,'model':model,'style':style,'feedback_enabled':enabled,
                        'n':len(rows),'correct':correct,'accuracy':correct/len(rows),
                        'patch_correct_but_record_invalid':sum(r['final_score']['correct'] and not r['final_score']['record_check_valid'] for r in rows),
                        **{k:summary[k] for k in ['record_check_valid_rate','llm_calls','output_tokens','generation_seconds','max_token_outputs','repaired_wrong_to_correct','damaged_correct_to_wrong','reference_plan_feasible_rate','plan_metric_n','cost_gap_n','conditional_mean_relative_cost_gap','by_stratum']}}
                    table.append(result);results[name]=rows
                first=results[f'{split}_{model}_{style}_no_feedback'];second=results[f'{split}_{model}_{style}_feedback']
                assert all(a['attempts'][0]==b['attempts'][0] and a['first_score']==b['first_score'] for a,b in zip(first,second))
    comparisons=[]
    for model in ['base','round3']:
        for enabled in ['no_feedback','feedback']:
            a=f'test_{model}_direct_{enabled}';b=f'test_{model}_records_{enabled}'
            comparisons.append({'comparison':'records_vs_direct','baseline':a,'run':b,**paired(results[a],results[b])})
        for style in ['direct','records']:
            a=f'test_{model}_{style}_no_feedback';b=f'test_{model}_{style}_feedback'
            comparisons.append({'comparison':'feedback_effect','baseline':a,'run':b,**paired(results[a],results[b])})
    write_json(out/'verification.json',verification);write_json(out/'all_results.json',table)
    write_json(out/'paired_comparisons.json',comparisons);write_jsonl(out/'errors.jsonl',errors)
    flat=[{k:v for k,v in r.items() if k!='by_stratum'} for r in table]
    out.mkdir(parents=True,exist_ok=True)
    with (out/'results.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines=['# LLM + Reasoning 冻结对照结果','',
        '四个条件：直接输出、直接输出+反馈、计算记录、计算记录+反馈。每个模型测试集均为相同的 120 个新合成实例；无/有反馈共享首次输出。开发集没有用于挑选方案。结果已由 CPU 对原始输出重新评分。','',
        '| 模型 | 输出 | 反馈 | 正确/120 | 修复成功 | 修复损害 | 输出 token |',
        '|---|---|---|---:|---:|---:|---:|']
    for r in table:
        if r['split']=='test':lines.append(f"| {r['model']} | {r['style']} | {r['feedback_enabled']} | {r['correct']}/120 | {r['repaired_wrong_to_correct']} | {r['damaged_correct_to_wrong']} | {r['output_tokens']} |")
    lines+=['','## 配对比较','', '| 对照 | 增幅（百分点） | 95% 区间 | 改善/退步 | 精确检验 p |','|---|---:|---|---|---:|']
    for r in comparisons:
        lo,hi=r['stratified_instance_bootstrap_ci95']
        lines.append(f"| {r['baseline']} → {r['run']} | {100*r['accuracy_difference']:.2f} | [{100*lo:.2f}, {100*hi:.2f}] | {r['improved']}/{r['regressed']} | {r['mcnemar_exact_two_sided_p']:.3g} |")
    lines+=['','## 解释边界','',
        '显式计算记录是模型生成的可检查中间结果，不是模型内部推理的忠实读出。工具只检查旧值、算术、原文片段及与修改的一致性，不读取隐藏标签，也不能保证百分比理解正确。记录条件的反馈增加了可检查信息，不能将差异全部归因于“思考”。',
        '本实验在查看历史错误后设计，使用新的合成实例，仍共享有限事件类型与模板。区间按层重采样实例，不能解释为跨任务泛化区间。多个比较未校正，均属探索性；单次训练种子、单次推理运行，不应选择性报告显著结果。',
        '生成时间是批次时间分摊后的总和，不是请求延迟。共享首次生成的两个分支的成本是各自独立部署的估计，不能相加作为实验真实总 GPU 时间。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'verification':verification,'test_results':[r for r in table if r['split']=='test']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
