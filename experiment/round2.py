"""Finite automatic three-arm training/evaluation pipeline, no final tests.

Each arm starts from the same base, not the first-round adapter. This is a
small single-seed development comparison, not a final generalization claim.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from .evaluation import normalized
from .io import digest, read_jsonl, write_json


def main():
    root = Path('results/round2')
    status_path = root/'status.json'
    if status_path.exists():
        raise FileExistsError('Round 2 already exists; inspect status before restarting.')
    config = 'configs/strong_prompt.json'
    arms = ['unfiltered_synthetic','verified_synthetic','gold_sft']
    validation = read_jsonl('data/hard_v1/validation.jsonl')
    validation_ids = {x['family_id'] for x in validation}
    audit = {}
    selected = {}
    for arm in arms:
        rows = read_jsonl(f'data/hard_v1/training_arms/{arm}.jsonl')
        assert len(rows) == 60 and len({x['family_id'] for x in rows}) == 60
        assert all(x['family_id'].startswith('train-') for x in rows)
        assert validation_ids.isdisjoint(x['family_id'] for x in rows)
        correct = sum(normalized(x['training_target']) == normalized(x['reference']) for x in rows)
        if arm != 'unfiltered_synthetic':assert correct == len(rows)
        audit[arm] = {'n':len(rows),'correct_training_targets':correct,'data_sha256':digest(rows)}
        selected[arm] = rows
    assert [x['id'] for x in selected['gold_sft']] == [x['id'] for x in selected['unfiltered_synthetic']]
    plan = {'seed':7506,'epochs':1,'learning_rate':1e-4,'lora_rank':8,
            'initialization':'same original base model for each arm',
            'config':json.loads(Path(config).read_text()),'arms':audit,
            'validation_sha256':digest(validation),'external_or_final_test_used':False,
            'warning':'Oracle-filtered arms may differ in difficulty; single seed, 60 training cases per arm.'}
    write_json(root/'plan.json',plan)
    stages=[]
    checkpoints={}
    for arm in arms:
        checkpoint=f'checkpoints/round2_{arm}_seed7506'
        checkpoints[arm]=checkpoint
        stages.append((f'train_{arm}', ['-u','-m','experiment.train','--config',config,
            '--data',f'data/hard_v1/training_arms/{arm}.jsonl','--output',checkpoint,
            '--epochs','1','--seed','7506','--learning-rate','0.0001']))
        for label,data in [('validation','data/hard_v1/validation.jsonl'),
                           ('challenge','data/development_challenge.jsonl')]:
            stages.append((f'{arm}_{label}', ['-u','-m','experiment.run','--config',config,
                '--data',data,'--output',str(root/f'{arm}_{label}'),
                '--adapter',checkpoint,'--repairs','1']))
    for label,base in [('validation','results/hard_v1_base_validation'),
                       ('challenge','results/qwen7b_challenge_v2')]:
        stages.append((f'report_{label}', ['-m','experiment.report','--runs',base,
            *[str(root/f'{arm}_{label}') for arm in arms], '--output',str(root/f'tables_{label}')]))
    status={'state':'running','completed_stages':[],'total_stages':len(stages),'pid':os.getpid()}
    for name,arguments in stages:
        status.update(stage=name,updated_utc=datetime.now(timezone.utc).isoformat())
        log=root/f'{name}.log'
        status['log']=str(log)
        write_json(status_path,status)
        print(f'START {name}; log={log}',flush=True)
        with log.open('w',encoding='utf-8') as stream:
            result=subprocess.run([sys.executable,*arguments],stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            status.update(state='failed',exit_code=result.returncode)
            write_json(status_path,status)
            raise RuntimeError(f'{name} failed; inspect {log}')
        status['completed_stages'].append(name)
        write_json(status_path,status)
        print(f'FINISH {name}',flush=True)
    checkpoint_hashes={}
    for arm,folder in checkpoints.items():
        p=Path(folder)/'adapter_model.safetensors'
        checkpoint_hashes[arm]={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    write_json(root/'checkpoint_hashes.json',checkpoint_hashes)
    status.update(state='completed',updated_utc=datetime.now(timezone.utc).isoformat(),
                  final_test_used=False,external_benchmark_used=False)
    write_json(status_path,status)
    print('Round 2 completed: three adapters, six evaluations and two comparison tables.',flush=True)


if __name__=='__main__':main()
