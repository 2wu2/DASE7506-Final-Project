"""Continue unchanged event study; validation-only ORQA parser correction."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
from .io import read_jsonl,write_json,digest
from . import optimization_v2_run as engine
from . import orqa_v2 as orqa

ROOT=Path('results/optimization_v3')


def main():
    if (ROOT/'status.json').exists():raise FileExistsError('Preserve existing optimization_v3.')
    engine.ROOT=ROOT;engine.orqa=orqa
    from .model import load,environment
    from .batch_inference import generate_batch
    import torch
    config=json.loads(Path('configs/strong_prompt.json').read_text());torch.manual_seed(7506)
    data={s:read_jsonl(f'data/event_tool_v1/{s}.jsonl') for s in ['dev','test']}
    official={s:orqa.dataset(s) for s in ['validation','test']}
    previous=Path('results/optimization_v2');old=json.loads((previous/'plan.json').read_text())
    assert json.loads((previous/'status.json').read_text())['state']=='stopped_protocol_gate'
    # Reuse only unchanged event runs; no ORQA test was previously generated.
    assert not (previous/'orqa_test_base').exists()
    for name,expected in old['source_sha256'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected,name
    reuse={}
    for split in ['dev','test']:
        for method in ['direct','calculator']:
            name=f'event_{split}_base_{method}';source=previous/name
            for path in source.glob('*'):
                if path.is_file():reuse[path.as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
            shutil.copytree(source,ROOT/name)
    shutil.copy2(previous/'base_event_gate.json',ROOT/'base_event_gate.json')
    adapter='checkpoints/round3_hard_replay_seed7506';sha=hashlib.sha256((Path(adapter)/'adapter_model.safetensors').read_bytes()).hexdigest()
    assert sha=='c6962eb07db5f00bf5777a54db048a1168c128fbff0e3fe00914eb9ef9572ee9'
    paths=list(old['source_sha256'])+['experiment/orqa_v2.py','experiment/optimization_v3_run.py','OPTIMIZATION_V3_PROTOCOL.md','experiment/model.py','configs/strong_prompt.json']
    plan={**old,'kind':'same_event_study_ORQA_validation_parser_fix','created_utc':datetime.now(timezone.utc).isoformat(),
        'environment':environment(),'source_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
        'reused_unchanged_event_files_sha256':reuse,'orqa_parser_change':'Accept explicit leading option letter followed by dot and option text; no target lookup.',
        'official_test_previously_run':False,'event_dataset_sha256':{s:digest(v) for s,v in data.items()},
        'orqa_dataset_sha256':{s:digest(v) for s,v in official.items()}}
    write_json(ROOT/'plan.json',plan)
    status={'state':'running','completed':[f'event_{s}_base_{m}' for s in ['dev','test'] for m in ['direct','calculator']],'total_stages':12}
    def save(stage):status.update(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat());write_json(ROOT/'status.json',status)
    def finish(stage):status['completed'].append(stage);save(stage)
    for model_name in ['base','round3']:
        save('load_'+model_name)
        model,tokenizer=load(config['model_id'],config['revision'],config['quantized'],adapter if model_name=='round3' else None)
        if model_name=='round3':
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
    print('Optimization v3 complete; unchanged event method and full ORQA.',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        path=ROOT/'status.json'
        if path.exists():
            status=json.loads(path.read_text());status.update(state='failed',error=f'{type(exc).__name__}: {exc}');write_json(path,status)
        raise
