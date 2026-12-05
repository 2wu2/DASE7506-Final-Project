"""Finite matched-budget QLoRA training and held-out evaluation pipeline."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from .io import read_jsonl,write_json,digest

ROOT=Path('results/intent_sft_v1')


def main():
    if (ROOT/'status.json').exists():raise FileExistsError('Preserve existing intent SFT run.')
    manifest=json.loads(Path('data/intent_sft_v1/manifest.json').read_text())
    for name in ['ordinary','paired','dev','test']:
        rows=read_jsonl(f'data/intent_sft_v1/{name}.jsonl');assert digest(rows)==manifest['sha256'][name]
        if name in ['ordinary','paired']:assert len(rows)==600 and all(r['family_id'].startswith('train-') for r in rows)
    common=['--config','configs/strong_prompt.json','--interface','event','--epochs','1','--seed','7506',
        '--learning-rate','0.00005','--warmup-ratio','0.05','--frozen-io-bf16','--micro-batch-size','4','--gradient-accumulation','2']
    models={'base':None,'round3':'checkpoints/round3_hard_replay_seed7506',
        'ordinary':'checkpoints/intent_ordinary_seed7506','paired':'checkpoints/intent_paired_seed7506'}
    sources=['experiment/train.py','experiment/intent_sft_data.py','experiment/intent_sft_eval.py','experiment/intent_sft_pipeline.py',
        'experiment/event_tool.py','experiment/model.py','experiment/optimization_v2_run.py','experiment/data.py','experiment/evaluation.py',
        'experiment/prompts.py','experiment/planning.py','experiment/batch_inference.py','configs/strong_prompt.json','INTENT_SFT_PROTOCOL.md']
    write_json(ROOT/'plan.json',{'kind':'matched_budget_event_SFT_sampling_comparison','created_utc':datetime.now(timezone.utc).isoformat(),
        'data':manifest,'source_sha256':{s:hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in sources},
        'models':models,'train_common_args':common,'expected_steps_per_arm':75,'same_base_initialization':True,
        'selection_rule':'new arms only: first correct, first pair both correct, fewer dev output tokens, ordinary wins exact tie',
        'test_all_models':True,'no_test_based_tuning':True,'not_contrastive_loss':True})
    status={'state':'running','completed_stages':[],'total_stages':12}
    def save():status['updated_utc']=datetime.now(timezone.utc).isoformat();write_json(ROOT/'status.json',status)
    def run(name,args):
        status.update(stage=name,log=str(ROOT/f'{name}.log'));save();print('START '+name,flush=True)
        with Path(status['log']).open('w') as stream:
            result=subprocess.run([sys.executable,'-u',*args],stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'{name} failed, exit={result.returncode}')
        status['completed_stages'].append(name);save();print('FINISH '+name,flush=True)
    run('training_smoke',['-m','experiment.train',*common,'--data','data/intent_sft_v1/ordinary.jsonl',
        '--output','checkpoints/intent_smoke_seed7506','--limit','8','--max-steps','2'])
    for arm in ['ordinary','paired']:
        run('train_'+arm,['-m','experiment.train',*common,'--data',f'data/intent_sft_v1/{arm}.jsonl','--output',models[arm]])
        path=Path(models[arm])/'adapter_model.safetensors'
        write_json(ROOT/f'{arm}_checkpoint_sha256.json',{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    for name,adapter in models.items():
        args=['-m','experiment.intent_sft_eval','--model-name',name,'--split','dev']
        if adapter:args+=['--adapter',adapter]
        run('dev_'+name,args)
    candidates=[]
    for arm in ['ordinary','paired']:
        rows=read_jsonl(ROOT/f'dev_{arm}/predictions.jsonl');s=json.loads((ROOT/f'dev_{arm}/summary.json').read_text())
        groups={r['family_id'] for r in rows}
        correct=sum(r['first_score']['correct'] for r in rows)
        both=sum(all(r['first_score']['correct'] for r in rows if r['family_id']==f) for f in groups)
        candidates.append({'arm':arm,'first_correct':correct,'first_pairs_correct':both,'dev_output_tokens':s['output_tokens'],
            'key':[correct,both,-s['output_tokens'],int(arm=='ordinary')]})
    chosen=max(candidates,key=lambda r:r['key'])
    write_json(ROOT/'selection.json',{'selected_arm':chosen['arm'],'adapter':models[chosen['arm']],
        'candidates':candidates,'used_test':False,'created_utc':datetime.now(timezone.utc).isoformat()})
    status['completed_stages'].append('dev_selection');save()
    for name,adapter in models.items():
        args=['-m','experiment.intent_sft_eval','--model-name',name,'--split','test']
        if adapter:args+=['--adapter',adapter]
        run('test_'+name,args)
    status.update(state='completed',stage='all_results_and_weights_saved');save()
    print('Event SFT training and full held-out comparison complete.',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        path=ROOT/'status.json'
        if path.exists():
            status=json.loads(path.read_text());status.update(state='failed',error=f'{type(exc).__name__}: {exc}');write_json(path,status)
        raise
