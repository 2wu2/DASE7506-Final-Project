"""CPU replay/verification and grouped reporting of frozen optimization v2."""
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from .io import read_jsonl,write_json,write_jsonl,digest
from . import event_tool,orqa
from .optimization_v2_run import event_score
from .reasoning_report import paired

ROOT=Path('results/optimization_v2')


def cluster_difference(base,adapted):
    assert [r['id'] for r in base]==[r['id'] for r in adapted]
    groups=defaultdict(list)
    for a,b in zip(base,adapted):
        assert a['context_sha256']==b['context_sha256']
        groups[a['context_sha256']].append(int(b['correct'])-int(a['correct']))
    count=np.array([len(v) for v in groups.values()]);sums=np.array([sum(v) for v in groups.values()])
    rng=np.random.default_rng(75062028);indices=rng.integers(0,len(groups),(5000,len(groups)))
    values=sums[indices].sum(axis=1)/count[indices].sum(axis=1)
    return {'contexts':len(groups),'n_questions':len(base),'accuracy_difference':float(sums.sum()/count.sum()),
        'context_cluster_ci95':np.quantile(values,[.025,.975]).tolist(),
        'improved':sum(not a['correct'] and b['correct'] for a,b in zip(base,adapted)),
        'regressed':sum(a['correct'] and not b['correct'] for a,b in zip(base,adapted)),
        'limitation':'Exact CONTEXT grouping only; related/paraphrased contexts may remain dependent; one model training seed.'}


def main():
    assert json.loads((ROOT/'status.json').read_text())['state']=='completed'
    plan=json.loads((ROOT/'plan.json').read_text(encoding='utf-8'))
    for name,sha in plan['source_sha256'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,name
    table=[];runs={};errors=[];attempts=0;orqa_rows={};official=[]
    for split in ['dev','test']:
        cases=read_jsonl(f'data/event_tool_v1/{split}.jsonl');assert digest(cases)==plan['event_dataset_sha256'][split]
        for model in ['base','round3']:
            for method in ['direct','calculator']:
                name=f'event_{split}_{model}_{method}';rows=read_jsonl(ROOT/name/'predictions.jsonl')
                summary=json.loads((ROOT/name/'summary.json').read_text(encoding='utf-8'))
                assert [r['id'] for r in rows]==[c['id'] for c in cases]
                for c,r in zip(cases,rows):
                    assert r['feedback']==event_tool.feedback(c,r['attempts'][0]['raw'],method)
                    assert len(r['attempts'])==(2 if r['feedback'] is not None else 1)
                    for i,a in enumerate(r['attempts']):
                        fresh,patch,trace=event_score(c,a['raw'],method);attempts+=1
                        assert fresh==(r['first_score'] if i==0 else r['final_score'])
                    assert (patch,trace)==(r['patch'],r['trace'])
                    if not r['final_score']['correct']:errors.append({'run':name,'case':c,'prediction':r})
                first=sum(r['first_score']['correct'] for r in rows);final=sum(r['final_score']['correct'] for r in rows)
                assert abs(final/len(rows)-summary['final']['update_accuracy'])<1e-12
                table.append({'run':name,'split':split,'model':model,'method':method,'n':len(rows),'first_correct':first,'final_correct':final,
                    'first_format_valid':sum(r['first_score']['format_valid'] for r in rows),'final_format_valid':sum(r['final_score']['format_valid'] for r in rows),
                    **{k:summary[k] for k in ['llm_calls','repairs','output_tokens','generation_seconds','max_token_outputs','improved_by_repair','damaged_by_repair','by_stratum']},
                    **{k:summary['final'][k] for k in ['reference_plan_feasible_rate','plan_metric_n','conditional_mean_relative_cost_gap','cost_gap_n']}})
                runs[name]=rows
    for split in ['validation','test']:
        cases=orqa.dataset(split);assert digest(cases)==plan['orqa_dataset_sha256'][split]
        for model in ['base','round3']:
            name=f'orqa_{split}_{model}';rows=read_jsonl(ROOT/name/'predictions.jsonl')
            assert len(rows)==len(cases)
            for i,(c,r) in enumerate(zip(cases,rows)):
                assert r['id']==i and r['question_type']==c['QUESTION_TYPE']
                assert r['context_sha256']==hashlib.sha256(c['CONTEXT'].encode()).hexdigest()
                pred=orqa.parse_answer(r['raw']);assert pred==r['predicted']
                assert r['correct']==(pred is not None and pred==c['TARGET_ANSWER'])
            saved=json.loads((ROOT/name/'summary.json').read_text(encoding='utf-8'));fresh=orqa.summarize(rows);assert fresh==saved
            by_context=defaultdict(list)
            for r in rows:by_context[r['context_sha256']].append(r['correct'])
            f1=[]
            for label in range(4):
                tp=sum(r['predicted']==label and c['TARGET_ANSWER']==label for c,r in zip(cases,rows))
                fp=sum(r['predicted']==label and c['TARGET_ANSWER']!=label for c,r in zip(cases,rows))
                fn=sum(r['predicted']!=label and c['TARGET_ANSWER']==label for c,r in zip(cases,rows))
                f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
            official.append({'run':name,'split':split,'model':model,**fresh,'contexts':len(by_context),
                'context_macro_accuracy':float(np.mean([np.mean(v) for v in by_context.values()])),'macro_f1':float(np.mean(f1))})
            orqa_rows[name]=rows
    comparisons=[]
    for model in ['base','round3']:
        a=f'event_test_{model}_direct';b=f'event_test_{model}_calculator'
        comparisons.append({'baseline':a,'run':b,'stage':'final',**paired(runs[a],runs[b])})
        first=lambda rows:[{**r,'final_score':r['first_score']} for r in rows]
        comparisons.append({'baseline':a,'run':b,'stage':'first',**paired(first(runs[a]),first(runs[b]))})
    grouped=cluster_difference(orqa_rows['orqa_test_base'],orqa_rows['orqa_test_round3'])
    out=ROOT/'tables';write_json(out/'event_results.json',table);write_json(out/'orqa_results.json',official)
    write_json(out/'event_comparisons.json',comparisons);write_json(out/'orqa_grouped_comparison.json',grouped)
    write_jsonl(out/'event_errors.jsonl',errors)
    verification={'verified':True,'event_attempts_reexecuted':attempts,'official_answers_rescored':sum(r['n'] for r in official),'new_llm_calls':0,
        'source_hashes_verified':True,'original_reference_labels_preserved':True}
    write_json(out/'verification.json',verification)
    flat=[{k:v for k,v in r.items() if k!='by_stratum'} for r in table]
    with (out/'event_results.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines=['# 事件提取计算器优化与正式 ORQA 结果','',
        '模型权重保持冻结。新合成测试与历史测试没有完全相同输入，但仍属于有限模板任务；所有协议门槛仅使用开发/验证集的可执行或可解析比例，未按测试得分选方案。','',
        '## 新合成测试（每组 120 条）','',
        '| 模型 | 方法 | 首次正确 | 最终正确 | 最终可执行 | 输出 token |','|---|---|---:|---:|---:|---:|']
    for r in table:
        if r['split']=='test':lines.append(f"| {r['model']} | {r['method']} | {r['first_correct']}/120 | {r['final_correct']}/120 | {r['final_format_valid']}/120 | {r['output_tokens']} |")
    lines+=['','计算器把事件意图编译成与直接输出相同的 patch，旧值来自原始模型，算术由工具执行。这是 LLM 提取与确定性计算的系统组合效应，不是模型内部推理能力的单独因果证明。模式/范围识别错误仍会生成语义错误的合法修改。','',
        '## ORQA 官方完整测试','',
        '| 模型 | 正确/1468 | 准确率 | 可解析 | 上下文数 | Macro-F1 |','|---|---:|---:|---:|---:|---:|']
    for r in official:
        if r['split']=='test':lines.append(f"| {r['model']} | {r['correct']}/1468 | {100*r['accuracy']:.2f}% | {r['parse_valid']}/1468 | {r['contexts']} | {r['macro_f1']:.4f} |")
    lo,hi=grouped['context_cluster_ci95']
    lines += ['',f"微调相对基础模型的问答准确率差异：{100*grouped['accuracy_difference']:.2f} 个百分点，按 CONTEXT 聚类的 95% 区间 [{100*lo:.2f}, {100*hi:.2f}]。逐题改善 {grouped['improved']} 条、退步 {grouped['regressed']} 条。",'',
        'ORQA 采用作者官方数据与答案、简化本地零样本 chat 适配，无专家推理或答案进入提示，没有重试。它衡量领域问答，不等于供应链模型修改或完整原论文评测流程复现。按完全相同 CONTEXT 分组仍可能低估更高层任务相关性。公开题目存在潜在预训练污染。','',
        '## 核验与复现','',
        '`python -m experiment.optimization_v2_report` 在 CPU 上重新执行所有模型修改并重评分 ORQA，检查固定源文件和数据哈希。不重新生成大模型输出。完整 GPU 推理入口为 `python -m experiment.optimization_v2_run`，须在新的结果目录/项目副本运行；原始目录禁止覆盖。',
        '详细分层结果、配对统计、错误案例和成本在 tables/；多项比较属探索性，单次训练种子与合成模板局限必须保留。']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'verification':verification,'event_test':[r for r in table if r['split']=='test'],'official_test':[r for r in official if r['split']=='test'],'orqa_comparison':grouped},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
