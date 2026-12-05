"""CPU replay, family-paired statistics, and reference-plan checks."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from .io import read_jsonl,write_json,write_jsonl,digest
from .event_tool import feedback
from .optimization_v2_run import event_score
from .recovery_stress import decision_metrics,reference_model
from .planning import compile_patch

ROOT=Path('results/recovery_stress_v1')


def pair_accuracy(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['family_id']].append(r['final_score']['correct'])
    assert all(len(v)==2 for v in groups.values())
    return sum(all(v) for v in groups.values()),len(groups)


def compare(base,tool):
    assert [r['id'] for r in base]==[r['id'] for r in tool]
    groups=defaultdict(list)
    for a,b in zip(base,tool):groups[(a['stratum'],a['family_id'])].append(int(b['final_score']['correct'])-int(a['final_score']['correct']))
    rng=np.random.default_rng(75062030);boot=np.zeros(5000)
    for s in sorted({key[0] for key in groups}):
        values=np.array([sum(v) for k,v in groups.items() if k[0]==s])
        boot+=rng.choice(values,(5000,len(values)),replace=True).sum(axis=1)
    return {'n_instances':len(base),'n_pairs':len(groups),
        'improved':sum(not a['final_score']['correct'] and b['final_score']['correct'] for a,b in zip(base,tool)),
        'regressed':sum(a['final_score']['correct'] and not b['final_score']['correct'] for a,b in zip(base,tool)),
        'accuracy_difference':sum(sum(v) for v in groups.values())/len(base),
        'stratified_pair_cluster_ci95':np.quantile(boot/len(base),[.025,.975]).tolist()}


def main():
    assert json.loads((ROOT/'status.json').read_text())['state']=='completed'
    plan=json.loads((ROOT/'plan.json').read_text(encoding='utf-8'))
    for name,sha in plan['source_sha256'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,name
    table=[];details=[];runs={};attempts=0
    for split in ['dev','test']:
        cases=read_jsonl(f'data/recovery_stress_v1/{split}.jsonl');assert digest(cases)==plan['dataset_sha256'][split]
        for model in ['base','round3']:
            for method in ['direct','calculator']:
                name=f'{split}_{model}_{method}';rows=read_jsonl(ROOT/name/'predictions.jsonl')
                assert [r['id'] for r in rows]==[c['id'] for c in cases]
                saved=json.loads((ROOT/name/'summary.json').read_text(encoding='utf-8'))
                decisions=[]
                for c,r in zip(cases,rows):
                    assert compile_patch(c['initial'],c['reference'])==reference_model(c)
                    assert r['feedback']==feedback(c,r['attempts'][0]['raw'],method)
                    assert len(r['attempts'])==(2 if r['feedback'] is not None else 1)
                    for i,a in enumerate(r['attempts']):
                        fresh,patch,trace=event_score(c,a['raw'],method);attempts+=1
                        assert fresh==(r['first_score'] if i==0 else r['final_score'])
                    assert (patch,trace)==(r['patch'],r['trace'])
                    metrics=decision_metrics(c,r['patch']);decisions.append(metrics)
                    if not r['final_score']['correct']:
                        details.append({'run':name,'id':r['id'],'family_id':r['family_id'],'stratum':c['stratum'],
                            'notice':c['notice'],'reference':c['reference'],'first_raw':r['attempts'][0]['raw'],
                            'final_raw':r['attempts'][-1]['raw'],'patch':r['patch'],'feedback':r['feedback'],'decision_metrics':metrics})
                correct=sum(r['final_score']['correct'] for r in rows);assert abs(correct/len(rows)-saved['final']['update_accuracy'])<1e-12
                pairs,pair_n=pair_accuracy(rows);gaps=[m['relative_cost_gap'] for m in decisions if m['relative_cost_gap'] is not None]
                table.append({'run':name,'split':split,'model':model,'method':method,'n':len(rows),
                    'first_correct':sum(r['first_score']['correct'] for r in rows),'final_correct':correct,'pairs_all_correct':pairs,'pairs_n':pair_n,
                    'protected_components_preserved':sum(m['protected_components_preserved'] for m in decisions),
                    'reference_plan_feasible':sum(m['reference_feasible'] for m in decisions),'plan_denominator':len(rows),
                    'conditional_mean_relative_cost_gap':float(np.mean(gaps)) if gaps else None,'cost_gap_n':len(gaps),
                    **{k:saved[k] for k in ['llm_calls','repairs','output_tokens','generation_seconds','improved_by_repair','damaged_by_repair','by_stratum']}})
                runs[name]=rows
    comparisons={m:compare(runs[f'test_{m}_direct'],runs[f'test_{m}_calculator']) for m in ['base','round3']}
    out=ROOT/'tables';write_json(out/'results.json',table);write_json(out/'paired_comparisons.json',comparisons)
    write_jsonl(out/'errors.jsonl',details)
    write_json(out/'verification.json',{'verified':True,'raw_attempts_rescored':attempts,'decision_plans_replayed':sum(r['n'] for r in table),
        'independent_reference_model_checked':True,'new_llm_calls':0,'source_and_data_hashes_verified':True})
    lines=['# 供应链中断恢复：配对推理压力测试','',
        '模型、提示、计算器和解码预算保持冻结；新建自有合成压力测试，不扩展 ORQA，不使用隐藏答案做反馈。每对共享初始模型，仅通知关键语义不同。开发 24 条/12 对，测试 120 条/60 对。','',
        '| 模型 | 方法 | 首次正确 | 最终正确 | 整对正确 | 保护组件保持 | 参考方案可行 |','|---|---|---:|---:|---:|---:|---:|']
    for r in table:
        if r['split']=='test':lines.append(f"| {r['model']} | {r['method']} | {r['first_correct']}/120 | {r['final_correct']}/120 | {r['pairs_all_correct']}/60 | {r['protected_components_preserved']}/120 | {r['reference_plan_feasible']}/120 |")
    lines+=['','## 按通知推理类型','', '| 模型/方法 | 类型 | 最终正确 |','|---|---|---:|']
    for r in table:
        if r['split']=='test':
            for s,values in r['by_stratum'].items():lines.append(f"| {r['model']}/{r['method']} | {s} | {values['correct']}/{values['n']} |")
    lines+=['','## 统计与决策成本','']
    for m,c in comparisons.items():
        lo,hi=c['stratified_pair_cluster_ci95']
        lines.append(f"- {m}：calculator 相对 direct 净增 {100*c['accuracy_difference']:.2f} 个百分点，按层重采样 pair 的区间 [{100*lo:.2f}, {100*hi:.2f}]；改善 {c['improved']}，退步 {c['regressed']}。")
    for r in table:
        if r['split']=='test':lines.append(f"- {r['model']}/{r['method']}：仅可行方案的平均相对成本差 {r['conditional_mean_relative_cost_gap']}，分母 {r['cost_gap_n']}/120。不可行方案不混入成本平均。")
    lines+=['','## 解释边界与复现','',
        '可执行不代表通知语义正确；目标值相同也不代表修改相同。组件保持按参考影响范围评价，只是离线指标，不是已部署的语义验证器。参考模型从隐藏语义参数独立构建；这些参数不进入模型或反馈。',
        '六层有限模板、两个冻结模型、单个训练种子；pair 聚类仍不能证明跨行业泛化。模型含无限高价应急采购及期末积压归零，不能把期末零缺货当成新方法产生的韧性收益。这是单次六周重新规划，不是滚动仿真。',
        'CPU 核验：`python -m experiment.recovery_stress_report`。从零 GPU 生成：在不含现有 `results/recovery_stress_v1` 的独立副本运行 `python -m experiment.recovery_stress_run`。不会重新训练权重；保留原始数据与哈希。']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'test':[r for r in table if r['split']=='test'],'comparisons':comparisons},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
