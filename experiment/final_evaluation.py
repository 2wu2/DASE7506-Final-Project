"""Frozen selected-model vs base evaluation; no training or model selection."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from .io import digest,read_jsonl,write_json


def main():
    root=Path('results/final_evaluation_v1')
    status_path=root/'status.json'
    if status_path.exists():raise FileExistsError('Final evaluation already exists; never overwrite.')
    config='configs/strong_prompt.json'
    adapter='checkpoints/round3_hard_replay_seed7506'
    weights=Path(adapter)/'adapter_model.safetensors'
    expected=json.loads(Path('results/round3/checkpoint_sha256.json').read_text())['sha256']
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==expected
    datasets={'original_test':'data/test.jsonl','arithmetic_generalization':'data/final_arithmetic_v1/test.jsonl'}
    manifest={'selected_adapter':adapter,'adapter_sha256':expected,
        'config':json.loads(Path(config).read_text()),
        'datasets':{name:{'path':p,'sha256':digest(read_jsonl(p)),'n':len(read_jsonl(p))} for name,p in datasets.items()},
        'selection_basis':'round-3 final epoch, selected using development evidence only',
        'max_structural_feedback':1,
        'freeze_rule':'No prompt/checkpoint/training changes based on these results; retain negative outcomes.',
        'legacy_ood_warning':'Combined events are now present in training; old ood.jsonl is not a strict held-out-event test for round 3.',
        'scope':'Original synthetic task plus pre-specified arithmetic shifts; not OptiGuide or industrial evidence.'}
    write_json(root/'plan.json',manifest)
    stages=[]
    for name,data in datasets.items():
        outputs=[]
        for arm in ['base','round3']:
            output=str(root/f'{name}_{arm}');outputs.append(output)
            args=['-u','-m','experiment.run','--config',config,'--data',data,'--output',output,'--repairs','1']
            if arm=='round3':args+=['--adapter',adapter]
            stages.append((f'{name}_{arm}',args))
        stages.append((f'{name}_report',['-m','experiment.report','--runs',*outputs,'--output',str(root/f'tables_{name}')]))
    status={'state':'running','completed_stages':[],'total_stages':len(stages)}
    for name,arguments in stages:
        status.update(stage=name,log=str(root/f'{name}.log'),updated_utc=datetime.now(timezone.utc).isoformat())
        write_json(status_path,status);print(f'START {name}',flush=True)
        with Path(status['log']).open('w',encoding='utf-8') as stream:
            result=subprocess.run([sys.executable,*arguments],stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            status.update(state='failed',exit_code=result.returncode);write_json(status_path,status)
            raise RuntimeError(f'{name} failed; inspect log')
        status['completed_stages'].append(name);write_json(status_path,status)
        print(f'FINISH {name}',flush=True)
    status.update(state='completed',updated_utc=datetime.now(timezone.utc).isoformat())
    write_json(status_path,status)
    print('Frozen evaluation completed; results retained regardless of outcome.',flush=True)


if __name__=='__main__':main()
