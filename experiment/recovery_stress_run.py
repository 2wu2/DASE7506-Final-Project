"""Frozen same-model/same-prompt supply-chain stress study, no ORQA calls."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
from .io import read_jsonl,write_json,digest
from .recovery_stress import reference_model
from .planning import compile_patch
from . import optimization_v2_run as engine

ROOT=Path('results/recovery_stress_v1')


def main():
    if (ROOT/'status.json').exists():raise FileExistsError('Preserve existing recovery stress results.')
    from .model import load,environment
    from .batch_inference import generate_batch
    import torch
    config=json.loads(Path('configs/strong_prompt.json').read_text());torch.manual_seed(7506)
    data={s:read_jsonl(f'data/recovery_stress_v1/{s}.jsonl') for s in ['dev','test']}
    for cases in data.values():
        for c in cases:assert compile_patch(c['initial'],c['reference'])==reference_model(c)
    adapter='checkpoints/round3_hard_replay_seed7506';sha=hashlib.sha256((Path(adapter)/'adapter_model.safetensors').read_bytes()).hexdigest()
    assert sha=='c6962eb07db5f00bf5777a54db048a1168c128fbff0e3fe00914eb9ef9572ee9'
    files=['experiment/recovery_stress.py','experiment/recovery_stress_run.py','experiment/event_tool.py',
        'experiment/optimization_v2_run.py','experiment/data.py','experiment/evaluation.py','experiment/planning.py',
        'experiment/prompts.py','experiment/model.py','experiment/batch_inference.py','configs/strong_prompt.json','RECOVERY_STRESS_PROTOCOL.md']
    write_json(ROOT/'plan.json',{'kind':'paired_supply_disruption_reasoning_stress','created_utc':datetime.now(timezone.utc).isoformat(),
        'models':['base','round3'],'methods':['direct','calculator'],'no_training':True,'unchanged_prompts':True,
        'adapter_sha256':sha,'environment':environment(),'dataset_sha256':{s:digest(v) for s,v in data.items()},
        'source_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files},
        'batch_size':8,'max_new_tokens':384,'max_repairs':1,'dev_gate_final_format_valid_min':.9,
        'rules':['No accuracy based selection','No hidden oracle in model inputs or feedback','Report pair accuracy and all failures']})
    engine.ROOT=ROOT;status={'state':'running','completed':[],'total_stages':8}
    def save(stage):status.update(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat());write_json(ROOT/'status.json',status)
    for model_name in ['base','round3']:
        save('load_'+model_name)
        model,tokenizer=load(config['model_id'],config['revision'],config['quantized'],adapter if model_name=='round3' else None)
        for split in ['dev','test']:
            gates=[]
            for method in ['direct','calculator']:
                name=f'{split}_{model_name}_{method}';save(name)
                result=engine.event_run(model,tokenizer,data[split],method,name,generate_batch)
                gates.append(result['final']['format_valid_rate']>=.9);status['completed'].append(name);save(name)
            if split=='dev':
                write_json(ROOT/f'{model_name}_dev_gate.json',{'passed':all(gates),'per_method_passed':gates,'uses_accuracy':False})
                if not all(gates):status['state']='stopped_protocol_gate';save(model_name+'_dev_gate');return
        del model,tokenizer
        import gc
        gc.collect();torch.cuda.empty_cache()
    status['state']='completed';save('all_results_saved')
    print('Supply-chain paired stress study complete.',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        path=ROOT/'status.json'
        if path.exists():
            status=json.loads(path.read_text());status.update(state='failed',error=f'{type(exc).__name__}: {exc}');write_json(path,status)
        raise
