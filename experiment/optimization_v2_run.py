"""Finite developer-gated event-tool and complete official ORQA evaluation."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
from .io import read_jsonl,write_json,write_jsonl,digest
from . import event_tool,orqa
from .evaluation import score,summarize

ROOT=Path('results/optimization_v2')


def event_score(case,raw,method):
    try:patch,trace=event_tool.decode(case,raw,method);result=score(case,json.dumps(patch))
    except (ValueError,KeyError,TypeError,IndexError):patch=None;trace=[];result=score(case,'INVALID')
    return result,patch,trace


def event_run(model,tokenizer,cases,method,name,generate_batch):
    folder=ROOT/name;rows=[]
    for start in range(0,len(cases),8):
        batch=cases[start:start+8]
        outputs=generate_batch(model,tokenizer,[event_tool.conversation(c,method) for c in batch],384)
        for case,(raw,usage) in zip(batch,outputs):
            first,patch,trace=event_score(case,raw,method)
            rows.append({'id':case['id'],'family_id':case['family_id'],'stratum':case['stratum'],
                'first_score':first,'final_score':first,'patch':patch,'trace':trace,
                'feedback':event_tool.feedback(case,raw,method),'attempts':[{'raw':raw,'usage':usage}]})
        write_jsonl(folder/'first_outputs.jsonl',rows)
        print(f'{name} first {len(rows)}/{len(cases)}',flush=True)
    pending=[j for j,r in enumerate(rows) if r['feedback'] is not None]
    for start in range(0,len(pending),8):
        indices=pending[start:start+8]
        outputs=generate_batch(model,tokenizer,[event_tool.conversation(cases[j],method,rows[j]['attempts'][0]['raw'],rows[j]['feedback']) for j in indices],384)
        for j,(raw,usage) in zip(indices,outputs):
            final,patch,trace=event_score(cases[j],raw,method)
            rows[j].update(final_score=final,patch=patch,trace=trace)
            rows[j]['attempts'].append({'raw':raw,'usage':usage})
        print(f'{name} repair {min(start+8,len(pending))}/{len(pending)}',flush=True)
    write_jsonl(folder/'predictions.jsonl',rows)
    result={'first':summarize([r['first_score'] for r in rows]),'final':summarize([r['final_score'] for r in rows]),
        'llm_calls':sum(len(r['attempts']) for r in rows),'repairs':len(pending),
        'output_tokens':sum(a['usage']['output_tokens'] for r in rows for a in r['attempts']),
        'input_tokens':sum(a['usage']['input_tokens'] for r in rows for a in r['attempts']),
        'generation_seconds':sum(a['usage']['seconds'] for r in rows for a in r['attempts']),
        'max_token_outputs':sum(a['usage']['output_tokens']>=384 for r in rows for a in r['attempts']),
        'improved_by_repair':sum(not r['first_score']['correct'] and r['final_score']['correct'] for r in rows),
        'damaged_by_repair':sum(r['first_score']['correct'] and not r['final_score']['correct'] for r in rows),
        'by_stratum':{s:{'n':sum(r['stratum']==s for r in rows),'correct':sum(r['stratum']==s and r['final_score']['correct'] for r in rows)} for s in sorted({r['stratum'] for r in rows})}}
    write_json(folder/'summary.json',result);return result


def orqa_run(model,tokenizer,cases,name,generate_batch):
    folder=ROOT/name;rows=[]
    for start in range(0,len(cases),8):
        batch=cases[start:start+8]
        outputs=generate_batch(model,tokenizer,[orqa.conversation(c) for c in batch],16)
        for j,(case,(raw,usage)) in enumerate(zip(batch,outputs),start):
            pred=orqa.parse_answer(raw)
            rows.append({'id':j,'context_sha256':hashlib.sha256(case['CONTEXT'].encode()).hexdigest(),
                'question_type':case['QUESTION_TYPE'],'raw':raw,'usage':usage,'predicted':pred,
                'correct':pred is not None and pred==case['TARGET_ANSWER']})
        write_jsonl(folder/'predictions.jsonl',rows)
        if len(rows)%80==0 or len(rows)==len(cases):print(f'{name} {len(rows)}/{len(cases)}',flush=True)
    result=orqa.summarize(rows);write_json(folder/'summary.json',result);return result


def main():
    if (ROOT/'status.json').exists():raise FileExistsError('Preserve existing optimization_v2 results.')
    from .model import load,environment
    from .batch_inference import generate_batch
    import torch
    config=json.loads(Path('configs/strong_prompt.json').read_text(encoding='utf-8'));torch.manual_seed(7506)
    data={s:read_jsonl(f'data/event_tool_v1/{s}.jsonl') for s in ['dev','test']}
    official={s:orqa.dataset(s) for s in ['validation','test']}
    adapter='checkpoints/round3_hard_replay_seed7506'
    sha=hashlib.sha256((Path(adapter)/'adapter_model.safetensors').read_bytes()).hexdigest()
    assert sha=='c6962eb07db5f00bf5777a54db048a1168c128fbff0e3fe00914eb9ef9572ee9'
    paths=['experiment/event_tool.py','experiment/orqa.py','experiment/optimization_v2_run.py','OPTIMIZATION_V2_PROTOCOL.md','experiment/data.py','experiment/evaluation.py','experiment/prompts.py','experiment/batch_inference.py']
    write_json(ROOT/'plan.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'kind':'event_extraction_calculator_plus_official_ORQA',
        'models':['base','round3'],'no_training':True,'adapter_sha256':sha,'environment':environment(),
        'event_dataset_sha256':{s:digest(v) for s,v in data.items()},'orqa_dataset_sha256':{s:digest(v) for s,v in official.items()},
        'orqa_revision':json.loads((orqa.ROOT/'source_manifest.json').read_text())['revision'],
        'event_methods':['direct','calculator'],'batch_size':8,'event_max_new_tokens':384,'event_max_repairs':1,
        'orqa_max_new_tokens':16,'orqa_retries':0,'gate':{'event_final_format_valid_min':.9,'orqa_validation_parse_valid_min':.9},
        'rules':['No test-score-based changes','No hidden answers in prompts or tool feedback','All failures retained'],
        'source_sha256':{name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in paths}})
    status={'state':'running','completed':[],'total_stages':12}
    def save(stage):status.update(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat());write_json(ROOT/'status.json',status)
    def finish(stage):status['completed'].append(stage);save(stage)
    for model_name in ['base','round3']:
        save('load_'+model_name)
        model,tokenizer=load(config['model_id'],config['revision'],config['quantized'],adapter if model_name=='round3' else None)
        gates=[]
        for method in ['direct','calculator']:
            name=f'event_dev_{model_name}_{method}';save(name)
            result=event_run(model,tokenizer,data['dev'],method,name,generate_batch)
            gates.append(result['final']['format_valid_rate']>=.9);finish(name)
        write_json(ROOT/f'{model_name}_event_gate.json',{'passed':all(gates),'per_method_passed':gates,'uses_accuracy':False})
        if not all(gates):status['state']='stopped_protocol_gate';save('event_gate_'+model_name);return
        for method in ['direct','calculator']:
            name=f'event_test_{model_name}_{method}';save(name)
            event_run(model,tokenizer,data['test'],method,name,generate_batch);finish(name)
        name=f'orqa_validation_{model_name}';save(name)
        result=orqa_run(model,tokenizer,official['validation'],name,generate_batch);finish(name)
        passed=result['parse_valid']/result['n']>=.9
        write_json(ROOT/f'{model_name}_orqa_gate.json',{'passed':passed,'parse_valid':result['parse_valid'],'n':result['n'],'uses_accuracy':False})
        if not passed:status['state']='stopped_protocol_gate';save('orqa_gate_'+model_name);return
        name=f'orqa_test_{model_name}';save(name)
        orqa_run(model,tokenizer,official['test'],name,generate_batch);finish(name)
        del model,tokenizer
        import gc
        gc.collect();torch.cuda.empty_cache()
    status['state']='completed';save('all_results_saved')
    print('Optimization v2 and complete ORQA evaluation finished.',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        path=ROOT/'status.json'
        if path.exists():
            status=json.loads(path.read_text());status.update(state='failed',error=f'{type(exc).__name__}: {exc}');write_json(path,status)
        raise
