"""Frozen 2x2 external coffee evaluation, evaluation-only and no paid APIs."""
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from .external_data import verify
from .io import write_json


def main():
    root=Path('results/external_coffee_v1')
    status_path=root/'status.json'
    if status_path.exists():raise FileExistsError('External coffee evaluation already exists; never overwrite.')
    verify('external_benchmarks')
    adapter='checkpoints/round3_hard_replay_seed7506'
    sha=hashlib.sha256((Path(adapter)/'adapter_model.safetensors').read_bytes()).hexdigest()
    assert sha==json.loads(Path('results/round3/checkpoint_sha256.json').read_text())['sha256']
    reference=json.loads(Path('results/external_coffee_reference/summary.json').read_text())
    assert reference['n']==reference['reference_matches']==273
    plan={'scope':'all 273 official coffee questions, seven macro families',
        'methods':['structured','ported_optiguide_restricted'],'models':['base','round3'],
        'selected_adapter':adapter,'adapter_sha256':sha,'max_repairs':1,
        'writer_max_new_tokens':384,'safeguard_max_new_tokens':16,
        'greedy':True,'seed':7506,'answer_tolerance':{'relative':1e-6,'absolute':1e-6},
        'rules':['Evaluate all questions, do not select based on success.',
                 'Repair uses executable errors, not published answers.',
                 'No model/prompt changes after observing outcomes.',
                 'Numeric equality does not prove mathematical equivalence.'],
        'original_optiguide_full_reproduction':False,
        'port_changes':['local Qwen driver instead of AutoGen orchestration',
                        'official Pyomo example with HiGHS instead of Gurobi',
                        'restricted expression executor and 40s subprocess timeout',
                        'one error-feedback repair, no natural-language interpretation stage'],
        'versions':{p:importlib.metadata.version(p) for p in ['torch','transformers','peft','pyomo','highspy']},
        'source_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
            ['experiment/coffee_run.py','experiment/coffee_interface.py','experiment/coffee_report.py']}}
    write_json(root/'plan.json',plan)
    lock=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True,check=True)
    (root/'requirements-lock.txt').write_text(lock.stdout,encoding='utf-8')
    stages=[]
    for model in ['base','round3']:
        for method in ['structured','ported_optiguide_restricted']:
            name=f'{method}_{model}'
            args=['-u','-m','experiment.coffee_run','--method',method,'--output',str(root/name)]
            if model=='round3':args+=['--adapter',adapter]
            stages.append((name,args))
    stages.append(('report',['-m','experiment.coffee_report']))
    status={'state':'running','completed_stages':[],'total_stages':len(stages)}
    for name,args in stages:
        status.update(stage=name,log=str(root/f'{name}.log'),updated_utc=datetime.now(timezone.utc).isoformat())
        write_json(status_path,status);print(f'START {name}',flush=True)
        with Path(status['log']).open('w',encoding='utf-8') as stream:
            result=subprocess.run([sys.executable,*args],stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            status.update(state='failed',exit_code=result.returncode);write_json(status_path,status)
            raise RuntimeError(f'{name} failed; inspect log')
        status['completed_stages'].append(name);write_json(status_path,status)
        print(f'FINISH {name}',flush=True)
    status.update(state='completed',updated_utc=datetime.now(timezone.utc).isoformat())
    write_json(status_path,status)
    print('Coffee 2x2 evaluation completed; this is an explicitly ported/restricted baseline.',flush=True)


if __name__=='__main__':main()
