"""CPU verification and task-separated reporting of the frozen transfer audit."""
import argparse
from collections import defaultdict,Counter
import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
from .io import read_jsonl,write_json,write_jsonl,digest
from .event_tool import feedback
from .optimization_v2_run import event_score
from .recovery_stress_report import compare,pair_accuracy
from .coffee_interface import BASE,canonical,expected_operation
from .coffee_run import match_answer,summarize as coffee_summary
from .verify_cloud_v3 import resolve
from .evaluation import normalized
from .data import reference_update
from .planning import compile_patch,solve,check_plan

ROOT=Path('results/transfer_audit_v1')
MODELS=['base','round3','ordinary','paired']
METHODS=['structured','ported_optiguide_restricted']


def j(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def local_decision(case,patch):
    result={'eligible':case['reference']['status']!='clarify','protected':False,'feasible':False,'gap':None}
    if patch is None:return result
    updated=compile_patch(case['initial'],patch);initial=case['initial']
    targets={(x['supplier'],x['week']) for x in case['reference']['capacity_updates']}
    batches={x['shipment_id'] for x in case['reference']['shipment_updates']}
    preserved=all(updated['capacity'][s][w-1]==initial['capacity'][s][w-1] for s in initial['capacity'] for w in range(1,initial['weeks']+1) if (s,w) not in targets)
    preserved &= all(a['quantity']==b['quantity'] and a['supplier']==b['supplier'] and (a['id'] in batches or a['arrival_week']==b['arrival_week']) for a,b in zip(updated['shipments'],initial['shipments']))
    result['protected']=bool(preserved)
    if not result['eligible']:return result
    expected=reference_update(case);solution=solve(updated)
    if solution['success']:
        result['feasible']=check_plan(expected,solution['plan'])['feasible']
        if result['feasible']:
            optimum=solve(expected);assert optimum['success']
            result['gap']=(solution['objective']-optimum['objective'])/max(abs(optimum['objective']),1e-9)
    return result


def grouped_difference(left,right,metric='answer_match'):
    assert [r['id'] for r in left]==[r['id'] for r in right]
    groups=defaultdict(list)
    for a,b in zip(left,right):groups[a['family_id']].append(int(b['final'][metric])-int(a['final'][metric]))
    values=list(groups.values());sums=np.array([sum(v) for v in values]);sizes=np.array([len(v) for v in values])
    rng=np.random.default_rng(75062050);indices=rng.integers(0,len(groups),(5000,len(groups)))
    samples=sums[indices].sum(axis=1)/sizes[indices].sum(axis=1)
    return {'n':len(left),'macro_groups':len(groups),'difference':float(sums.sum()/sizes.sum()),
        'cluster_ci95':np.quantile(samples,[.025,.975]).tolist(),
        'warning':'Only seven coffee groups; one source model, one training seed; exploratory, no multiple-comparison adjustment.'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reexecute-coffee',action='store_true');parser.add_argument('--wording-only',action='store_true');args=parser.parse_args()
    if not args.wording_only:assert j(ROOT/'status.json')['state']=='completed'
    plan=j(ROOT/'plan.json');out=ROOT/'tables'
    for path,sha in plan['source_sha256'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha,path
    for path,sha in plan['reused_baseline_files_sha256'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha,path
    for model,sha in plan['adapter_sha256'].items():assert hashlib.sha256((Path(plan['models'][model])/'adapter_model.safetensors').read_bytes()).hexdigest()==sha
    wording=[];wruns={};word_errors=[];word_attempts=0
    for style in ['canonical','paraphrase']:
        cases=read_jsonl(f'data/transfer_wording_v1/{style}.jsonl');assert digest(cases)==plan['wording_data']['sha256'][style]
        for model in MODELS:
            name=f'wording_{model}_{style}';folder=ROOT/name;meta=j(folder/'run.json');rows=read_jsonl(folder/'predictions.jsonl');saved=j(folder/'summary.json')
            assert meta['data_sha256']==digest(cases)
            assert meta['adapter_sha256']==plan['adapter_sha256'].get(model)
            assert [r['id'] for r in rows]==[c['id'] for c in cases]
            templates=defaultdict(list);decisions=[]
            for c,r in zip(cases,rows):
                assert r['feedback']==feedback(c,r['attempts'][0]['raw'],'calculator')
                assert len(r['attempts'])==(2 if r['feedback'] is not None else 1)
                for i,a in enumerate(r['attempts']):
                    fresh,patch,trace=event_score(c,a['raw'],'calculator');word_attempts+=1
                    assert fresh==(r['first_score'] if i==0 else r['final_score'])
                assert (patch,trace)==(r['patch'],r['trace'])
                decisions.append(local_decision(c,patch))
                key=c['stratum']+':form'+str(int(c['family_id'].rsplit('-',1)[1])%3)
                templates[key].append(r['final_score']['correct'])
                if not r['final_score']['correct']:word_errors.append({'model':model,'style':style,'id':r['id'],'source_case_id':c['source_case_id'],
                    'notice':c['notice'],'reference':c['reference'],'prediction':r})
            first=sum(r['first_score']['correct'] for r in rows);final=sum(r['final_score']['correct'] for r in rows);pairs,pair_n=pair_accuracy(rows)
            gaps=[m['gap'] for m in decisions if m['gap'] is not None]
            assert abs(final/len(rows)-saved['final']['update_accuracy'])<1e-12
            wording.append({'model':model,'style':style,'n':len(rows),'first_correct':first,'final_correct':final,'pairs_correct':pairs,'pairs_n':pair_n,
                **{k:saved[k] for k in ['llm_calls','output_tokens','generation_seconds','repairs','by_stratum']},
                **{k:saved['final'][k] for k in ['reference_plan_feasible_rate','plan_metric_n','conditional_mean_relative_cost_gap','cost_gap_n']},
                'extended_plan_eligible':sum(m['eligible'] for m in decisions),'extended_plan_feasible':sum(m['feasible'] for m in decisions),
                'protected_components_preserved':sum(m['protected'] for m in decisions),
                'extended_conditional_mean_gap':float(np.mean(gaps)) if gaps else None,'extended_cost_gap_n':len(gaps),
                'by_template':{k:{'n':len(v),'correct':sum(v)} for k,v in templates.items()}})
            wruns[(model,style)]=[{**r,'id':c['source_case_id']} for c,r in zip(cases,rows)]
    word_comparisons=[]
    for model in MODELS:
        a=wruns[(model,'canonical')];b=wruns[(model,'paraphrase')]
        groups=defaultdict(list)
        for x,y in zip(a,b):groups[x['family_id']].append(x['final_score']['correct'] and y['final_score']['correct'])
        word_comparisons.append({'model':model,**compare(a,b),
            'both_wordings_correct':sum(x['final_score']['correct'] and y['final_score']['correct'] for x,y in zip(a,b)),
            'patch_consistent_across_wordings':sum(x['patch'] is not None and y['patch'] is not None and normalized(x['patch'])==normalized(y['patch']) for x,y in zip(a,b)),
            'same_wrong_patch_across_wordings':sum(x['patch'] is not None and y['patch'] is not None and normalized(x['patch'])==normalized(y['patch']) and not x['final_score']['correct'] for x,y in zip(a,b)),
            'all_four_per_family_correct':sum(all(v) for v in groups.values()),'families':len(groups)})
    word_model_comparisons=[]
    for style in ['canonical','paraphrase']:
        for a,b in [('base','ordinary'),('base','paired'),('round3','paired'),('ordinary','paired')]:
            word_model_comparisons.append({'style':style,'baseline':a,'model':b,**compare(wruns[(a,style)],wruns[(b,style)])})
    if args.wording_only:
        write_json(out/'wording_results.json',wording);write_json(out/'wording_comparisons.json',word_comparisons)
        write_json(out/'wording_model_comparisons.json',word_model_comparisons)
        write_jsonl(out/'wording_errors.jsonl',word_errors)
        write_json(out/'wording_verification.json',{'verified':True,'wording_attempts_rescored':word_attempts,'coffee_not_yet_verified':True,'new_llm_calls':0})
        print(json.dumps({'wording':[{k:r[k] for k in ['model','style','final_correct','pairs_correct']} for r in wording],
            'comparisons':word_comparisons},ensure_ascii=False,indent=2));return
    questions=j(BASE/'benchmark/QAs/coffee.benchmark.json')['questions'];coffee=[];cruns={};tasks={};requests=[]
    for model in MODELS:
        for method in METHODS:
            name=f'coffee_{method}_{model}';fresh=(ROOT/name).exists();folder=ROOT/name if fresh else Path('results/external_coffee_v3_cloud')/f'{method}_{model}'
            rows=read_jsonl(folder/'predictions.jsonl');meta=j(folder/'run.json');saved=j(folder/'summary.json')
            assert saved['complete'] and len(rows)==273 and meta['questions_sha256']==digest(questions) and meta['batch_size']==8
            for i,(q,r) in enumerate(zip(questions,rows)):
                assert r['id']==f'optiguide:coffee:{i:04d}'
                guards=[c['raw'] for c in r['calls'] if c['role']=='safeguard']
                if method!= 'structured':assert len(guards)==len(r['attempts'])
                for index,a in enumerate(r['attempts']):
                    assert match_answer(a['execution'],q)==a['answer_match']
                    if method=='structured':assert (bool(a['execution'].get('executable')) and canonical(a['execution']['patch'])==canonical(expected_operation(q)))==a['operation_match']
                    approved=method=='structured' or bool(re.fullmatch(r'SAFE[.!]?',guards[index].strip().upper()))
                    if not approved:assert not a['execution'].get('executable')
                    if fresh and approved:
                        key=hashlib.sha256((method+'\0'+a['raw']).encode()).hexdigest();tasks[key]={'method':method,'raw':a['raw']}
                        requests.append((name,r['id'],index,key,a,q))
                assert r['first']==r['attempts'][0] and r['final']==r['attempts'][-1]
            computed=coffee_summary(rows)
            for field in ['n','first','final','llm_calls','output_tokens','input_tokens','final_by_type']:assert computed[field]==saved[field]
            families=defaultdict(list)
            for r in rows:families[r['family_id']].append(r['final']['answer_match'])
            coffee.append({'model':model,'method':method,'n':273,'reused_historical_run':not fresh,
                'first_correct':sum(r['first']['answer_match'] for r in rows),'final_correct':sum(r['final']['answer_match'] for r in rows),
                'final_executable':sum(r['final']['execution'].get('executable',False) for r in rows),
                'final_operation_match':sum(r['final']['operation_match'] for r in rows) if method=='structured' else None,
                'objective_matches_without_operation_match':sum(r['final']['answer_match'] and not r['final']['operation_match'] for r in rows) if method=='structured' else None,
                'all_correct_macro_groups':sum(all(v) for v in families.values()),'macro_groups':len(families),
                **{k:saved[k] for k in ['llm_calls','output_tokens','input_tokens','generation_seconds','final_by_type']},
                'execution_errors':dict(Counter(a['execution'].get('error','unknown') for r in rows for a in r['attempts'] if not a['execution'].get('executable')))})
            cruns[(model,method)]=rows
    coffee_comparisons=[]
    for model in MODELS:
        coffee_comparisons.append({'type':'interface_difference','model':model,**grouped_difference(cruns[(model,METHODS[1])],cruns[(model,METHODS[0])])})
    for method in METHODS:
        for model in ['ordinary','paired']:
            for baseline in ['base','round3']:
                coffee_comparisons.append({'type':'model_transfer','method':method,'baseline':baseline,'model':model,**grouped_difference(cruns[(baseline,method)],cruns[(model,method)])})
    verification={'verified':True,'wording_attempts_rescored':word_attempts,'cached_coffee_answers_rescored':8*273,
        'fresh_coffee_independently_reexecuted':False,'new_llm_calls':0,'source_data_and_weight_hashes_verified':True}
    execution_fingerprint=digest({'tasks':sorted(tasks),'executor_sources':{k:v for k,v in plan['source_sha256'].items() if 'coffee' in k or 'planning' in k or 'evaluation' in k}})
    execution_path=out/'independent_coffee_execution.json'
    def reviewed_numeric_variations(record):
        review_path=out/'numeric_replay_review.json';audit_path=out/'hash_seed_audit.json'
        if not review_path.exists() or not audit_path.exists():return False
        review=j(review_path);audit=j(audit_path)
        stable=all(len(set(x['fixed_output_final_correct_by_seed']))==1 and x['fixed_output_final_correct_by_seed'][0]==x['archived_final_correct'] for x in audit['summary'])
        stable &= all(len(set(x['answer_match_by_seed']))==1 and len({v['executable'] for v in x['by_seed']})==1 for x in audit['variable_executions'])
        return bool(review['strict_record_sha256']==hashlib.sha256(execution_path.read_bytes()).hexdigest()
            and review['fingerprint']==execution_fingerprint and review['answer_and_execution_agree_for_all'] and stable)
    if execution_path.exists():
        previous=j(execution_path)
        if previous.get('fingerprint')==execution_fingerprint and not previous['mismatches']:
            verification.update(fresh_coffee_independently_reexecuted=True,unique_coffee_outputs=previous['unique_outputs'],exact_numeric_replay=True)
        elif previous.get('fingerprint')==execution_fingerprint and reviewed_numeric_variations(previous):
            verification.update(fresh_coffee_independently_reexecuted=True,unique_coffee_outputs=previous['unique_outputs'],
                exact_numeric_replay=False,numeric_variations_reviewed=len(previous['mismatches']),hash_seed_final_scores_stable_for_tested_seeds=True)
    write_json(out/'wording_results.json',wording);write_json(out/'wording_comparisons.json',word_comparisons);write_jsonl(out/'wording_errors.jsonl',word_errors)
    write_json(out/'wording_model_comparisons.json',word_model_comparisons)
    write_json(out/'coffee_results.json',coffee);write_json(out/'coffee_comparisons.json',coffee_comparisons)
    if args.reexecute_coffee:
        resolved={}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures={pool.submit(resolve,t):key for key,t in tasks.items()}
            for future in concurrent.futures.as_completed(futures):
                resolved[futures[future]]=future.result()
                if len(resolved)%100==0:print(f'Independent coffee execution {len(resolved)}/{len(tasks)}',flush=True)
        mismatches=[]
        for name,case,index,key,a,q in requests:
            fresh=resolved[key];old=a['execution']
            same=bool(fresh.get('executable'))==bool(old.get('executable')) and match_answer(fresh,q)==a['answer_match']
            if fresh.get('executable') and old.get('executable'):
                same &= fresh.get('status')==old.get('status')
                if fresh.get('status')=='optimal':same &= math.isclose(fresh['objective'],old['objective'],rel_tol=1e-7,abs_tol=1e-6)
            if not same:mismatches.append({'run':name,'id':case,'attempt':index,'fresh':fresh})
        write_json(execution_path,{'fingerprint':execution_fingerprint,'unique_outputs':len(resolved),'mismatches':mismatches})
        verification.update(fresh_coffee_independently_reexecuted=True,unique_coffee_outputs=len(resolved),verified=not mismatches)
        if mismatches:
            audit=subprocess.run([sys.executable,'-u','-m','experiment.coffee_order_audit'])
            if audit.returncode or not reviewed_numeric_variations(j(execution_path)):
                write_json(out/'verification.json',verification);raise RuntimeError('Independent score/executability mismatch or unreviewed numerical variation.')
            verification.update(verified=True,exact_numeric_replay=False,numeric_variations_reviewed=len(mismatches),hash_seed_final_scores_stable_for_tested_seeds=True)
        else:verification['exact_numeric_replay']=True
    write_json(out/'verification.json',verification)
    lines=['# 最新事件微调权重：公开coffee与措辞迁移审计','',
        '本轮没有训练或改提示。coffee是已查看公开问题上的跨接口评测；新措辞审计含60个新初始模型、120个语义实例和240个输入，不能当作240个独立场景。','',
        '## 配对措辞结果','', '| 模型 | 既有句型/120 | 新措辞/120 | 新措辞整对/60 | 变换后对→错 | 错→对 | 两种措辞均正确/120 |','|---|---:|---:|---:|---:|---:|---:|']
    for model in MODELS:
        a=next(r for r in wording if r['model']==model and r['style']=='canonical');b=next(r for r in wording if r['model']==model and r['style']=='paraphrase');c=next(r for r in word_comparisons if r['model']==model)
        lines.append(f"| {model} | {a['final_correct']} | {b['final_correct']} | {b['pairs_correct']} | {c['regressed']} | {c['improved']} | {c['both_wordings_correct']} |")
    lines+=['','每种改写保持原始模型与参考修改不变，三种措辞模板按family固定。测试由历史错误启发，不声称完全独立的真实语言分布。模板共享使按family区间不能代表跨模板或跨行业不确定性。',
        '两种措辞产生相同patch不一定正确；同错一致与双正确数量在JSON中分开保存。扩展方案评价包含撤回后的原模型，排除需要澄清的实例；按eligible分母报告可行性，仅在可行方案上统计成本差，所有字段见wording_results.json。','',
        '## 公开coffee（每组273题）','', '| 模型 | 接口 | 答案匹配 | 操作匹配 | 可执行 | 全对宏观组/7 |','|---|---|---:|---:|---:|---:|']
    for r in coffee:lines.append(f"| {r['model']} | {r['method']} | {r['final_correct']}/273 | {str(r['final_operation_match'])+'/273' if r['final_operation_match'] is not None else '未测'} | {r['final_executable']}/273 | {r['all_correct_macro_groups']} |")
    lines+=['','基础与旧round3结果在提示/源文件/软件版本一致时复用，原始哈希已核验；并非同一时段随机交错的速度试验。最新两adapter各在两个接口完整运行，没有按分数排除模型或重选提示。',
        'Python流程是OptiGuide提示的受限移植：相同Qwen、HiGHS、guard和一次反馈；没有完整AutoGen/解释阶段。执行限制影响成绩，不能据此宣布优于原版OptiGuide。只有一个coffee底层模型及七个宏观题组，不是多场景泛化。',
        '答案匹配按目标值/不可行状态计，操作匹配仅对结构化接口测量；不能将其等同于所有代码的语义等价。宏观组全对数也不等于原论文跨实验的AC，不能直接与其93%排名。',
        '配对差异与区间见tables/。七个宏观组、单个训练种子、多项探索性比较限制结论。没有根据当前结果再训练或修改方法。','',
        '## 核验与复现','',
        'CPU：`python -m experiment.transfer_report --reexecute-coffee`，重新评分措辞输出，并对新生成的coffee唯一程序/修改独立重执行。无新LLM调用。',
        'GPU：在无现有transfer_audit_v1结果的新项目副本运行 `python -m experiment.transfer_pipeline`；加 `--fresh-baselines` 可重新生成基础/round3的四组coffee基线，避免复用历史输出。需保留所有四个checkpoint及固定数据/配置。']
    if verification.get('exact_numeric_replay') is False:
        audit=j(out/'hash_seed_audit.json')
        lines+=['','## 数值重放边界','',
            f"严格重执行记录中保留 {verification['numeric_variations_reviewed']} 处目标值不一致：错误Python程序在循环中覆盖同名Pyomo约束，而宿主实体列表来自set，最后保留的约束受hash顺序影响。这些差异不改变本次答案匹配或执行有效性判定。对四模型的 {audit['unique_normalized_snippets']} 个可归一化Python片段做 {len(audit['seeds'])} 个固定hash种子重放，已报告匹配数均保持不变；{len(audit['variable_executions'])} 次尝试存在数值变化。这不是完整交互重跑，也不穷尽所有种子，不能宣称逐题目标值全部精确复现。原始差异、复核与顺序敏感性记录均保留在tables/。"]
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'wording':[{k:r[k] for k in ['model','style','final_correct','pairs_correct']} for r in wording],
        'coffee':[{k:r[k] for k in ['model','method','final_correct','final_executable']} for r in coffee],'verification':verification},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
