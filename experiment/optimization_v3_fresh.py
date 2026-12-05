"""From-scratch optimized study; no dependency on historical gate failure."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
from .io import read_jsonl,write_json,digest
from . import optimization_v2_run as engine
from . import orqa_v2 as orqa

ROOT=Path('results/optimization_v3')


def main():
    if (ROOT/'status.json').exists():raise FileExistsError('Use a new project copy for fresh inference; preserve archived results.')
    engine.ROOT=ROOT;engine.orqa=orqa
    from .model import load,environment
    from .batch_inference import generate_batch
    import torch
    config=json.loads(Path('configs/strong_prompt.json').read_text());torch.manual_seed(7506)
    data={s:read_jsonl(f'data/event_tool_v1/{s}.jsonl') for s in ['dev','test']}
    official={s:orqa.dataset(s) for s in ['validation','test']}
    adapter='checkpoints/round3_hard_replay_seed7506';sha=hashlib.sha256((Path(adapter)/'adapter_model.safetensors').read_bytes()).hexdigest()
    assert sha=='c6962eb07db5f00bf5777a54db048a1168c128fbff0e3fe00914eb9ef9572ee9'
    paths=['experiment/event_tool.py','experiment/orqa.py','experiment/orqa_v2.py','experiment/optimization_v2_run.py',
        'experiment/optimization_v3_fresh.py','experiment/model.py','experiment/data.py','experiment/evaluation.py',
        'experiment/prompts.py','experiment/batch_inference.py','configs/strong_prompt.json','OPTIMIZATION_V2_PROTOCOL.md','OPTIMIZATION_V3_PROTOCOL.md']
    write_json(ROOT/'plan.json',{'kind':'from_scratch_event_tool_and_official_ORQA','created_utc':datetime.now(timezone.utc).isoformat(),
        'models':['base','round3'],'no_training':True,'adapter_sha256':sha,'environment':environment(),
        'event_dataset_sha256':{s:digest(v) for s,v in data.items()},'orqa_dataset_sha256':{s:digest(v) for s,v in official.items()},
        'orqa_revision':json.loads((orqa.ROOT/'source_manifest.json').read_text())['revision'],
        'event_methods':['direct','calculator'],'batch_size':8,'event_max_new_tokens':384,'event_max_repairs':1,
        'orqa_max_new_tokens':16,'orqa_retries':0,'reused_unchanged_event_files_sha256':{},
        'source_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
        'gate':{'event_final_format_valid_min':.9,'orqa_validation_parse_valid_min':.9}})
    status={'state':'running','completed':[],'total_stages':12}
    def save(stage):status.update(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat());write_json(ROOT/'status.json',status)
    def finish(stage):status['completed'].append(stage);save(stage)
    for model_name in ['base','round3']:
        save('load_'+model_name)
        model,tokenizer=load(config['model_id'],config['revision'],config['quantized'],adapter if model_name=='round3' else None)
        gates=[]
        for method in ['direct','calculator']:
            name=f'event_dev_{model_name}_{method}';save(name)
            result=engine.event_run(model,tokenizer,data['dev'],method,name,generate_batch)
            gates.append(result['final']['format_valid_rate']>=.9);finish(name)
        write_json(ROOT/f'{model_name}_event_gate.json',{'passed':all(gates),'per_method_passed':gates,'uses_accuracy':False})
        if not all(gates):status['state']='stopped_protocol_gate';save('event_gate_'+model_name);return
        for method in ['direct','calculator']:
            name=f'event_test_{model_name}_{method}';save(name)
            engine.event_run(model,tokenizer,data['test'],method,name,generate_batch);finish(name)
        name=f'orqa_validation_{model_name}';save(name)
        result=engine.orqa_run(model,tokenizer,official['validation'],name,generate_batch);finish(name)
        passed=result['parse_valid']/result['n']>=.9
        write_json(ROOT/f'{model_name}_orqa_gate.json',{'passed':passed,'parse_valid':result['parse_valid'],'n':result['n'],'uses_accuracy':False})
        if not passed:status['state']='stopped_protocol_gate';save('orqa_gate_'+model_name);return
        name=f'orqa_test_{model_name}';save(name)
        engine.orqa_run(model,tokenizer,official['test'],name,generate_batch);finish(name)
        del model,tokenizer
        import gc
        gc.collect();torch.cuda.empty_cache()
    status['state']='completed';save('all_results_saved')


if __name__=='__main__':main()
