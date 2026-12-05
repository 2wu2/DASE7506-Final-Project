"""Run finite cloud setup and compatibility checks on an authorized instance.

Store dependencies, weights, caches and outputs on the data disk. This does not
start full training or rerun the external benchmark automatically.
"""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def main():
    reuse_image_torch='--reuse-image-torch' in sys.argv
    project=Path(__file__).resolve().parents[1]
    root=project.parent
    os.chdir(project)
    prepare_status=root/'environment_prepare_status.json'
    while prepare_status.exists():
        try:prepared=json.loads(prepare_status.read_text())
        except json.JSONDecodeError:
            time.sleep(2);continue
        if prepared['state']=='completed':break
        if prepared['state']=='failed':raise RuntimeError('Independent environment preparation failed; inspect its log.')
        print('Waiting for independent environment preparation: '+prepared.get('stage',''),flush=True)
        time.sleep(20)
    out=project/'results/cloud_startup'
    out.mkdir(parents=True,exist_ok=True)
    status_path=out/'status.json'
    if status_path.exists():raise FileExistsError('Cloud bootstrap already started; inspect before restarting.')
    for folder in ['cache/pip','cache/huggingface','tmp','models/qwen7b_verified']:
        (root/folder).mkdir(parents=True,exist_ok=True)
    os.environ.update(PIP_CACHE_DIR=str(root/'cache/pip'),HF_HOME=str(root/'cache/huggingface'),
        TMPDIR=str(root/'tmp'),PYTHONUNBUFFERED='1',PYTHONUTF8='1',PIP_DISABLE_PIP_VERSION_CHECK='1')
    model=root/'models/qwen7b_verified'
    assets=project/'cloud_assets/qwen_config'
    asset_hashes=json.loads((assets/'asset_sha256.json').read_text())
    for name,expected in asset_hashes.items():
        p=assets/name
        if hashlib.sha256(p.read_bytes()).hexdigest()!=expected:raise ValueError('Cloud asset hash mismatch')
        shutil.copy2(p,model/name)
    python=root/'venv/bin/python'
    status={'state':'running','completed_stages':[],'pid':os.getpid(),'root':str(root),'total_stages':9,
        'torch_policy':'reuse image PyTorch; differs from local 2.9.1' if reuse_image_torch else 'install pinned 2.9.1'}
    def save():
        status['updated_utc']=datetime.now(timezone.utc).isoformat()
        temporary=status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(status,indent=2)+'\n');temporary.replace(status_path)
    def run(name,command):
        status.update(stage=name,log=str(out/f'{name}.log'));save()
        print(f'START {name}',flush=True)
        with Path(status['log']).open('w') as stream:
            result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            status.update(state='failed',exit_code=result.returncode);save()
            raise RuntimeError(f'{name} failed; inspect log')
        status['completed_stages'].append(name);save();print(f'FINISH {name}',flush=True)
    run('create_environment',[sys.executable,'-m','venv',str(root/'venv'),*(['--system-site-packages'] if reuse_image_torch else [])])
    if reuse_image_torch:
        run('verify_image_torch',[str(python),'-c','import torch; assert torch.cuda.is_available(); assert torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'])
    else:
        run('install_torch',[str(python),'-m','pip','install','torch==2.9.1','--index-url','https://download.pytorch.org/whl/cu128'])
    run('install_project_dependencies',[str(python),'-m','pip','install','-r','requirements.txt','-r','requirements-external-solver.txt'])
    run('dependency_check',[str(python),'-m','pip','check'])
    run('tests',[str(python),'-m','pytest','-q'])
    run('verified_base_download',[str(python),'-u','-m','experiment.download','--config','configs/strong_prompt.json',
        '--output',str(model),'--source','modelscope','--metadata-file',str(assets/'source_metadata.json')])
    os.environ.update(EXPERIMENT_MODEL_PATH=str(model),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    # Paired inference smoke uses development examples, not final/external cases.
    run('base_inference_smoke',[str(python),'-u','-m','experiment.run','--config','configs/strong_prompt.json',
        '--data','data/pilot.jsonl','--limit','6','--output',str(out/'base_pilot6'),'--repairs','1'])
    run('adapter_inference_smoke',[str(python),'-u','-m','experiment.run','--config','configs/strong_prompt.json',
        '--data','data/pilot.jsonl','--limit','6','--output',str(out/'adapter_pilot6'),
        '--adapter','checkpoints/round3_hard_replay_seed7506','--repairs','1'])
    run('training_two_step_smoke',[str(python),'-u','-m','experiment.train','--config','configs/strong_prompt.json',
        '--data','data/hard_v1/train.jsonl','--limit','24','--max-steps','2','--frozen-io-bf16',
        '--output','checkpoints/cloud_compatibility_smoke'])
    with (out/'requirements-lock-linux.txt').open('w') as stream:
        subprocess.run([str(python),'-m','pip','freeze'],stdout=stream,check=True)
    status.update(state='completed',note='Environment and smoke tests complete; no full experiment launched. Instance remains running.')
    save();print(status['note'],flush=True)


if __name__=='__main__':main()
