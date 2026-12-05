"""Finite frozen 2x2 reasoning/feedback study; no training or test selection."""
import hashlib
import json
from pathlib import Path
import time
from .io import read_jsonl, write_json, write_jsonl, digest
from .reasoning import conversation, feedback, evaluate
from .evaluation import summarize

ROOT=Path('results/reasoning_v1')


def main():
    if (ROOT/'status.json').exists():raise FileExistsError('Reasoning run already exists; preserve archived evidence.')
    from .model import load, environment
    from .batch_inference import generate_batch
    import torch
    config=json.loads(Path('configs/strong_prompt.json').read_text());torch.manual_seed(7506)
    data={s:read_jsonl(f'data/reasoning_v1/{s}.jsonl') for s in ['dev','test']}
    adapter='checkpoints/round3_hard_replay_seed7506'
    plan={'kind':'frozen_exploratory_structured_reasoning_2x2','models':['base','round3'],
        'styles':['direct','records'],'feedback':[False,True],'batch_size':8,'max_new_tokens':768,
        'max_repairs':1,'dataset_sha256':{s:digest(v) for s,v in data.items()},
        'adapter_sha256':hashlib.sha256((Path(adapter)/'adapter_model.safetensors').read_bytes()).hexdigest(),
        'shared_first_outputs':True,'no_training':True,'no_dev_score_based_selection':True,
        'environment':environment(),'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest()
          for p in [Path('experiment/reasoning.py'),Path('experiment/reasoning_run.py'),Path('experiment/data.py'),Path('experiment/evaluation.py'),Path('REASONING_PROTOCOL.md')]}}
    assert plan['adapter_sha256']=='c6962eb07db5f00bf5777a54db048a1168c128fbff0e3fe00914eb9ef9572ee9'
    write_json(ROOT/'plan.json',plan)
    status={'state':'running','completed':[]};write_json(ROOT/'status.json',status)
    for model_name in ['base','round3']:
        status.update(stage='load_'+model_name);write_json(ROOT/'status.json',status)
        model,tokenizer=load(config['model_id'],config['revision'],config['quantized'],
                             adapter=adapter if model_name=='round3' else None)
        for split,cases in data.items():
            for style in ['direct','records']:
                name=f'{split}_{model_name}_{style}';start=time.perf_counter();rows=[]
                status.update(stage=name);write_json(ROOT/'status.json',status)
                for i in range(0,len(cases),8):
                    batch=cases[i:i+8]
                    generated=generate_batch(model,tokenizer,[conversation(c,style) for c in batch],768)
                    for c,(raw,usage) in zip(batch,generated):
                        first=evaluate(c,raw,style)
                        rows.append({'id':c['id'],'family_id':c['family_id'],'stratum':c['stratum'],
                            'first_score':first,'final_score':first,'attempts':[{'raw':raw,'usage':usage}],
                            'feedback':feedback(c,raw,style)})
                    write_jsonl(ROOT/name/'first_outputs.jsonl',rows)
                    print(f'{name} first {len(rows)}/{len(cases)}',flush=True)
                no_feedback=[dict(r) for r in rows]
                pending=[i for i,r in enumerate(rows) if r['feedback'] is not None]
                for i in range(0,len(pending),8):
                    indices=pending[i:i+8]
                    generated=generate_batch(model,tokenizer,[conversation(cases[j],style,rows[j]['attempts'][0]['raw'],rows[j]['feedback']) for j in indices],768)
                    for j,(raw,usage) in zip(indices,generated):
                        # Assign a NEW list; no-feedback branch preserves the exact first attempt.
                        rows[j]={**rows[j],'attempts':rows[j]['attempts']+[{'raw':raw,'usage':usage}],
                                 'final_score':evaluate(cases[j],raw,style)}
                for enabled,values in [(False,no_feedback),(True,rows)]:
                    folder=ROOT/(name+('_feedback' if enabled else '_no_feedback'))
                    write_jsonl(folder/'predictions.jsonl',values)
                    result=summarize([r['final_score'] for r in values])
                    result.update(record_check_valid_rate=sum(r['final_score']['record_check_valid'] for r in values)/len(values),
                        llm_calls=sum(len(r['attempts']) for r in values),
                        input_tokens=sum(a['usage']['input_tokens'] for r in values for a in r['attempts']),
                        output_tokens=sum(a['usage']['output_tokens'] for r in values for a in r['attempts']),
                        generation_seconds=sum(a['usage']['seconds'] for r in values for a in r['attempts']),
                        max_token_outputs=sum(a['usage']['output_tokens']>=768 for r in values for a in r['attempts']),
                        repaired_wrong_to_correct=sum(not r['first_score']['correct'] and r['final_score']['correct'] for r in values),
                        damaged_correct_to_wrong=sum(r['first_score']['correct'] and not r['final_score']['correct'] for r in values),
                        by_stratum={s:{'n':sum(r['stratum']==s for r in values),'correct':sum(r['stratum']==s and r['final_score']['correct'] for r in values)} for s in sorted({r['stratum'] for r in values})})
                    write_json(folder/'summary.json',result)
                status['completed'].append(name);status['stage_wall_seconds']=time.perf_counter()-start;write_json(ROOT/'status.json',status)
        del model,tokenizer
        import gc
        gc.collect();torch.cuda.empty_cache()
    status.update(state='completed',stage='all_eight_test_conditions_saved');write_json(ROOT/'status.json',status)
    print('Frozen reasoning comparison completed.',flush=True)


if __name__=='__main__':main()
