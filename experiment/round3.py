"""Finite improved-data SFT pipeline with frozen prompts and automatic evaluation."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from .io import read_jsonl,write_json,digest


def main():
    root=Path('results/round3')
    status_path=root/'status.json'
    if status_path.exists():raise FileExistsError('Round 3 already exists; inspect before restarting.')
    smoke=json.loads(Path('checkpoints/bf16_io_smoke/training_manifest.json').read_text())
    assert smoke['arguments']['frozen_io_bf16'] and smoke['metrics']['train_steps_per_second']>0
    data='data/round3/train.jsonl'
    rows=read_jsonl(data)
    manifest=json.loads(Path('data/round3/manifest.json').read_text())
    assert digest(rows)==manifest['data_sha256']
    checkpoint='checkpoints/round3_hard_replay_seed7506'
    config='configs/strong_prompt.json'
    train_args=['-u','-m','experiment.train','--config',config,'--data',data,'--output',checkpoint,
        '--epochs','2','--seed','7506','--learning-rate','0.00005',
        '--warmup-ratio','0.05','--frozen-io-bf16','--checkpoint-steps','15']
    plan={'kind':'development_recipe_improvement_not_single_factor_ablation',
        'data':manifest,'config':json.loads(Path(config).read_text()),'train_command':[sys.executable,*train_args],
        'expected_optimizer_steps':90,'initialize_from':'original pinned Qwen base',
        'changes':['all 240 hard training targets instead of 60 selected examples',
                   '120 easy replay examples','two epochs','learning rate 5e-5 with 5% warmup',
                   'frozen input/output embeddings BF16; normalization parameters remain FP32'],
        'selection_rule':'Report final epoch checkpoint even if it degrades; no checkpoint selection on final test.',
        'test_or_external_benchmark_used':False}
    write_json(root/'plan.json',plan)
    stages=[('train',train_args)]
    baselines={'hard_validation':'results/hard_v1_base_validation',
               'easy_validation':'results/base_v2_validation',
               'challenge':'results/qwen7b_challenge_v2'}
    eval_data={'hard_validation':'data/hard_v1/validation.jsonl',
               'easy_validation':'data/validation.jsonl',
               'challenge':'data/development_challenge.jsonl'}
    for name,path in eval_data.items():
        stages.append((f'evaluate_{name}',['-u','-m','experiment.run','--config',config,
            '--data',path,'--output',str(root/name),'--adapter',checkpoint,'--repairs','1']))
        stages.append((f'report_{name}',['-m','experiment.report','--runs',baselines[name],
            str(root/name),'--output',str(root/f'tables_{name}')]))
    status={'state':'running','completed_stages':[],'total_stages':len(stages)}
    for name,arguments in stages:
        status.update(stage=name,updated_utc=datetime.now(timezone.utc).isoformat(),log=str(root/f'{name}.log'))
        write_json(status_path,status)
        print(f'START {name}; log={status["log"]}',flush=True)
        with Path(status['log']).open('w',encoding='utf-8') as stream:
            result=subprocess.run([sys.executable,*arguments],stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            status.update(state='failed',exit_code=result.returncode);write_json(status_path,status)
            raise RuntimeError(f'{name} failed; inspect its log')
        status['completed_stages'].append(name);write_json(status_path,status)
        print(f'FINISH {name}',flush=True)
    adapter=Path(checkpoint)/'adapter_model.safetensors'
    write_json(root/'checkpoint_sha256.json',{'path':str(adapter),'sha256':hashlib.sha256(adapter.read_bytes()).hexdigest()})
    status.update(state='completed',updated_utc=datetime.now(timezone.utc).isoformat(),final_test_used=False)
    write_json(status_path,status)
    print('Round 3 completed; final tests and external benchmarks remain unused.',flush=True)


if __name__=='__main__':main()
