"""CPU-only independent scoring, selection audit, and trained-weight checks."""
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
from .io import read_jsonl,write_json,write_jsonl,digest
from .optimization_v2_run import event_score
from .event_tool import feedback
from .recovery_stress_report import compare,pair_accuracy

ROOT=Path('results/intent_sft_v1')


def weight_audit(path):
    raw=path.read_bytes();size=struct.unpack('<Q',raw[:8])[0];header=json.loads(raw[8:8+size]);start=8+size
    count=0;nonzero_b=0;b_norm=0.
    for key,meta in header.items():
        if key=='__metadata__':continue
        a,b=meta['data_offsets'];data=raw[start+a:start+b];dtype=meta['dtype']
        if dtype=='F32':values=np.frombuffer(data,dtype='<f4')
        elif dtype=='F16':values=np.frombuffer(data,dtype='<f2').astype(np.float32)
        elif dtype=='BF16':values=(np.frombuffer(data,dtype='<u2').astype(np.uint32)<<16).view(np.float32)
        else:raise ValueError('Unsupported adapter dtype '+dtype)
        assert np.isfinite(values).all();count+=1
        if 'lora_B' in key:
            norm=float(np.dot(values.astype(np.float64),values.astype(np.float64)));b_norm+=norm
            nonzero_b+=norm>0
    assert nonzero_b>0
    return {'sha256':hashlib.sha256(raw).hexdigest(),'finite_tensors':count,'nonzero_lora_B_tensors':nonzero_b,'lora_B_joint_norm':b_norm**.5}


def main():
    assert json.loads((ROOT/'status.json').read_text())['state']=='completed'
    plan=json.loads((ROOT/'plan.json').read_text(encoding='utf-8'));selection=json.loads((ROOT/'selection.json').read_text())
    assert not selection['used_test']
    for path,sha in plan['source_sha256'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha,path
    training=[];weights={}
    for arm in ['ordinary','paired']:
        adapter=Path(plan['models'][arm]);m=json.loads((adapter/'training_manifest.json').read_text())
        rows=read_jsonl(f'data/intent_sft_v1/{arm}.jsonl')
        assert digest(rows)==m['data_sha256']==plan['data']['sha256'][arm]
        assert m['purpose']=='research_training' and m['n']==600
        args=m['arguments'];assert args['interface']=='event' and args['epochs']==1 and args['max_steps']==-1
        assert args['micro_batch_size']*args['gradient_accumulation']==8
        progress=json.loads((adapter/'training_progress.json').read_text());assert progress['step']==75 and progress['phase']=='checkpoint_saved'
        weights[arm]=weight_audit(adapter/'adapter_model.safetensors')
        saved=json.loads((ROOT/f'{arm}_checkpoint_sha256.json').read_text());assert weights[arm]['sha256']==saved['sha256']
        training.append({'arm':arm,'n':m['n'],'optimizer_steps':75,'total_tokens':m['total_training_tokens'],
            'train_runtime_seconds':m['metrics']['train_runtime'],'train_loss':m['metrics']['train_loss'],
            'peak_gpu_memory_bytes':m['peak_gpu_memory_bytes'],'weights':weights[arm]})
    assert weights['ordinary']['sha256']!=weights['paired']['sha256']
    results=[];runs={};errors=[];attempts=0
    for split in ['dev','test']:
        cases=read_jsonl(f'data/intent_sft_v1/{split}.jsonl');assert digest(cases)==plan['data']['sha256'][split]
        for model in plan['models']:
            name=f'{split}_{model}';rows=read_jsonl(ROOT/name/'predictions.jsonl');assert [r['id'] for r in rows]==[c['id'] for c in cases]
            meta=json.loads((ROOT/name/'run.json').read_text());assert meta['data_sha256']==digest(cases)
            if model in weights:assert meta['adapter_sha256']==weights[model]['sha256']
            saved=json.loads((ROOT/name/'summary.json').read_text(encoding='utf-8'))
            for c,r in zip(cases,rows):
                assert r['feedback']==feedback(c,r['attempts'][0]['raw'],'calculator')
                assert len(r['attempts'])==(2 if r['feedback'] is not None else 1)
                for index,a in enumerate(r['attempts']):
                    fresh,patch,trace=event_score(c,a['raw'],'calculator');attempts+=1
                    assert fresh==(r['first_score'] if index==0 else r['final_score'])
                assert (patch,trace)==(r['patch'],r['trace'])
                if not r['final_score']['correct']:errors.append({'model':model,'split':split,'id':r['id'],'notice':c['notice'],'reference':c['reference'],'prediction':r})
            pairs,pair_n=pair_accuracy(rows);first=sum(r['first_score']['correct'] for r in rows);final=sum(r['final_score']['correct'] for r in rows)
            assert abs(final/len(rows)-saved['final']['update_accuracy'])<1e-12
            first_pairs=pair_accuracy([{**r,'final_score':r['first_score']} for r in rows])[0]
            results.append({'split':split,'model':model,'n':len(rows),'first_correct':first,'final_correct':final,
                'first_format_valid':sum(r['first_score']['format_valid'] for r in rows),
                'final_format_valid':sum(r['final_score']['format_valid'] for r in rows),
                'first_pairs_correct':first_pairs,'final_pairs_correct':pairs,'pairs_n':pair_n,
                **{k:saved['final'][k] for k in ['reference_plan_feasible_rate','plan_metric_n','conditional_mean_relative_cost_gap','cost_gap_n']},
                **{k:saved[k] for k in ['llm_calls','repairs','output_tokens','generation_seconds','improved_by_repair','damaged_by_repair','by_stratum']}})
            runs[name]=rows
    ranks=[]
    for model in ['ordinary','paired']:
        r=next(r for r in results if r['split']=='dev' and r['model']==model)
        ranks.append(([r['first_correct'],r['first_pairs_correct'],-r['output_tokens'],int(model=='ordinary')],model))
    assert max(ranks)[1]==selection['selected_arm']
    comparisons=[]
    for a,b in [('ordinary','paired'),('base','ordinary'),('base','paired'),('round3','ordinary'),('round3','paired')]:
        for stage in ['first','final']:
            left=runs['test_'+a];right=runs['test_'+b]
            if stage=='first':
                left=[{**r,'final_score':r['first_score']} for r in left];right=[{**r,'final_score':r['first_score']} for r in right]
            comparisons.append({'baseline':a,'run':b,'stage':stage,**compare(left,right),
                'improved_cases_previously_noncompilable':sum(not x['final_score']['correct'] and y['final_score']['correct'] and not x['final_score']['format_valid'] for x,y in zip(left,right)),
                'improved_cases_previously_compilable_but_wrong':sum(not x['final_score']['correct'] and y['final_score']['correct'] and x['final_score']['format_valid'] for x,y in zip(left,right))})
    out=ROOT/'tables';write_json(out/'results.json',results);write_json(out/'training_and_weights.json',training)
    write_json(out/'comparisons.json',comparisons);write_jsonl(out/'errors.jsonl',errors)
    write_json(out/'verification.json',{'verified':True,'raw_attempts_rescored':attempts,'training_targets_and_hashes_checked':True,
        'nonzero_trained_weights_checked':True,'dev_only_selection_verified':True,'new_llm_calls':0})
    lines=['# 事件意图 SFT：普通与配对上下文采样','',
        '两组各600条、75步，从同一原始基座独立训练，使用同一事件提示与计算器。配对组共享上下文，普通组上下文独立；这是采样配方比较，没有对比损失，也没有严格逐句逐参数匹配，不能将所有差异唯一归因于配对。','',
        f"开发集预先选择的新模型：**{selection['selected_arm']}**。以下保留所有模型的新测试结果，不按测试成绩重选。",'',
        '| 模型 | 首次正确 | 最终正确 | 首次可编译 | 首次整对正确 | 最终整对正确 | 输出token |','|---|---:|---:|---:|---:|---:|---:|']
    for r in results:
        if r['split']=='test':lines.append(f"| {r['model']} | {r['first_correct']}/120 | {r['final_correct']}/120 | {r['first_format_valid']}/120 | {r['first_pairs_correct']}/60 | {r['final_pairs_correct']}/60 | {r['output_tokens']} |")
    lines+=['','## 训练与权重','']
    for t in training:lines.append(f"- {t['arm']}：{t['optimizer_steps']}步，{t['total_tokens']}个训练token，{t['train_runtime_seconds']:.2f}秒，训练loss={t['train_loss']:.6f}，LoRA-B联合范数={t['weights']['lora_B_joint_norm']:.6f}。")
    lines+=['','## 配对比较','']
    for c in comparisons:
        lo,hi=c['stratified_pair_cluster_ci95']
        lines.append(f"- {c['stage']}，{c['baseline']}→{c['run']}：{100*c['accuracy_difference']:.2f}个百分点，pair聚类区间[{100*lo:.2f},{100*hi:.2f}]，改善{c['improved']}、退步{c['regressed']}。")
    lines+=['','## 解释与复现','',
        '数据由历史错误启发，但新输入、family与旧数据没有完全重复。新开发/测试有部分新措辞，关键句型仍有共享；有限合成模板与单个训练种子限制泛化结论。主指标为编译后的精确修改，不把事件JSON的字面形式当作唯一等价答案。',
        '开发选择只在两个新adapter中进行，不意味着该adapter已证明优于基础模型或已被部署。若基础模型表现最好，应如实报告。相同样本数/步数不等于严格相同token预算。',
        '提升可能同时来自接口合规与事件理解。comparisons.json 分别报告改善样本中，旧输出不可编译的数量与旧输出可编译但错误的数量；不将总准确率增幅全部解释为推理能力提高。',
        'CPU核验：`python -m experiment.intent_sft_report`。新GPU复现入口：在新项目副本且不含本轮结果、smoke及新adapter目录时运行 `python -m experiment.intent_sft_pipeline`。保留固定数据、配置、权重和哈希；不会继续旧round3训练。']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'training':training,'test_results':[r for r in results if r['split']=='test'],'selection':selection},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
