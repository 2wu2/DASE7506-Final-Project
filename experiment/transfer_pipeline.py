"""Finite frozen-model transfer audit; no training, tuning or model filtering."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from .io import write_json,read_jsonl,digest

ROOT=Path('results/transfer_audit_v1')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--fresh-baselines',action='store_true');args=parser.parse_args()
    if (ROOT/'status.json').exists():raise FileExistsError('Preserve existing transfer audit.')
    from .model import environment
    from .coffee_protocol_v3 import system_prompt
    env=environment();baseline_files={}
    old=Path('results/external_coffee_v3_cloud')
    if not args.fresh_baselines:
        plan=json.loads((old/'plan.json').read_text())
        for name,sha in plan['source_sha256'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,name
        for model in ['base','round3']:
            for method in ['structured','ported_optiguide_restricted']:
                folder=old/f'{method}_{model}';meta=json.loads((folder/'run.json').read_text())
                assert meta['environment']['packages']==env['packages']
                assert meta['environment']['gpu']==env['gpu'] and meta['batch_size']==8
                assert meta['system_prompt']==system_prompt(method)[0]
                for filename in ['predictions.jsonl','summary.json','run.json']:
                    p=folder/filename;baseline_files[p.as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    models={'base':None,'round3':'checkpoints/round3_hard_replay_seed7506',
            'ordinary':'checkpoints/intent_ordinary_seed7506','paired':'checkpoints/intent_paired_seed7506'}
    hashes={m:hashlib.sha256((Path(p)/'adapter_model.safetensors').read_bytes()).hexdigest() for m,p in models.items() if p}
    assert hashes=={'round3':'c6962eb07db5f00bf5777a54db048a1168c128fbff0e3fe00914eb9ef9572ee9',
        'ordinary':'1c72a27a5bc3efd5500bce36d133fde18019f9ebc2c30de5bbc02b9c8d462475',
        'paired':'68d0b2cddbd09411051483228b1f28d26338e0c5d82c326419faf1877337c2e9'}
    manifest=json.loads(Path('data/transfer_wording_v1/manifest.json').read_text())
    for style in ['canonical','paraphrase']:assert digest(read_jsonl(f'data/transfer_wording_v1/{style}.jsonl'))==manifest['sha256'][style]
    files=['experiment/transfer_pipeline.py','experiment/transfer_wording.py','experiment/transfer_eval.py','experiment/intent_sft_data.py',
        'experiment/event_tool.py','experiment/optimization_v2_run.py','experiment/coffee_run_v3.py','experiment/coffee_protocol_v3.py',
        'experiment/coffee_interface_v3.py','experiment/coffee_interface_v2.py','experiment/coffee_interface.py',
        'experiment/coffee_run.py','experiment/coffee_run_v2.py','experiment/coffee_reference.py','experiment/batch_inference.py',
        'experiment/model.py','experiment/data.py','experiment/planning.py','experiment/evaluation.py','experiment/prompts.py',
        'configs/strong_prompt.json','TRANSFER_AUDIT_PROTOCOL.md']
    write_json(ROOT/'plan.json',{'kind':'frozen_latest_adapter_external_and_wording_transfer','created_utc':datetime.now(timezone.utc).isoformat(),
        'environment':env,'models':models,'adapter_sha256':hashes,'wording_data':manifest,'fresh_baselines':args.fresh_baselines,
        'reused_baseline_files_sha256':baseline_files,'source_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files},
        'batch_size':8,'max_new_tokens':384,'max_repairs':1,'new_training':False,'no_test_based_selection':True,
        'coffee_status':'previously inspected public benchmark, not blind or native full OptiGuide',
        'scope':'coffee only; one source optimization model, seven macro groups, no multi-scenario claim'})
    coffee_models=list(models) if args.fresh_baselines else ['ordinary','paired']
    status={'state':'running','completed_stages':[],'total_stages':4+2*len(coffee_models)}
    def save():status['updated_utc']=datetime.now(timezone.utc).isoformat();write_json(ROOT/'status.json',status)
    def run(name,argv):
        status.update(stage=name,log=str(ROOT/f'{name}.log'));save();print('START '+name,flush=True)
        with Path(status['log']).open('w') as stream:
            result=subprocess.run([sys.executable,'-u',*argv],stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'{name} failed ({result.returncode})')
        status['completed_stages'].append(name);save();print('FINISH '+name,flush=True)
    for model,adapter in models.items():
        argv=['-m','experiment.transfer_eval','--model-name',model]
        if adapter:argv+=['--adapter',adapter]
        run('wording_'+model,argv)
    for model in coffee_models:
        for method in ['structured','ported_optiguide_restricted']:
            name=f'coffee_{method}_{model}'
            argv=['-m','experiment.coffee_run_v3','--method',method,'--output',str(ROOT/name),'--batch-size','8']
            if models[model]:argv+=['--adapter',models[model]]
            run(name,argv)
    status.update(state='completed',stage='all_transfer_outputs_saved');save()


if __name__=='__main__':
    try:main()
    except Exception as exc:
        p=ROOT/'status.json'
        if p.exists():
            status=json.loads(p.read_text());status.update(state='failed',error=f'{type(exc).__name__}: {exc}');write_json(p,status)
        raise
