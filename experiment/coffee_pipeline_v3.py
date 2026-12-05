"""Finite pilot-gated cloud comparison. Frozen model, no additional training."""
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from .io import read_jsonl,write_json,digest


def main():
    root=Path('results/external_coffee_v3_cloud');status_path=root/'status.json'
    if status_path.exists():raise FileExistsError('Cloud v3 already exists; inspect before restarting.')
    adapter='checkpoints/round3_hard_replay_seed7506'
    sha=hashlib.sha256((Path(adapter)/'adapter_model.safetensors').read_bytes()).hexdigest()
    assert sha==json.loads(Path('results/round3/checkpoint_sha256.json').read_text())['sha256']
    startup=json.loads(Path('results/cloud_startup/status.json').read_text());assert startup['state']=='completed'
    benchmark=Path('results/cloud_batch_benchmark_v1/selection.json')
    selection=json.loads(benchmark.read_text());batch=selection['batch_size']
    assert batch in [1,4,8]
    pilot=read_jsonl('data/coffee_protocol_pilot_v2.jsonl');assert len(pilot)==14
    plan={'kind':'post_audit_v3_batched_exploratory_fresh_interaction','batch_size':batch,'cpu_executor_workers':4,'batch_benchmark_sha256':hashlib.sha256(benchmark.read_bytes()).hexdigest(),'adapter_sha256':sha,
        'weights_frozen':True,'pilot_n':14,'pilot_sha256':digest(pilot),
        'pilot_gate':{'first_executable_min':0.8,'final_executable_min':0.9,
                      'applies_to':'every model/interface pilot, no accuracy-based selection'},
        'full_evaluation':'all 273 official coffee questions per run; four fixed runs',
        'methods':['structured','ported_optiguide_restricted'],'models':['base','round3'],
        'changes':['v2 lossless normalization','bare single-operation JSON / amendment-only Python contract',
                   'same mathematical source with both insertion markers, no host solve/print footer','bounded dictionary iteration and boolean filters'],
        'inference':{'greedy':True,'seed':7506,'writer_new_tokens':384,'guard_new_tokens':16,'max_repairs':1},
        'baseline':'Official OptiGuide prompt-based restricted port, not native full implementation.',
        'rules':['No training or model changes.','Stop if any pilot fails gate.','Do not change this recipe based on full benchmark outcomes.',
                 'Do not describe reused public questions as new blind evaluation.','Keep all failures and report execution coverage.'],
        'versions':{p:importlib.metadata.version(p) for p in ['torch','transformers','peft','pyomo','highspy']},
        'source_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
            ['experiment/coffee_run_v3.py','experiment/coffee_interface_v3.py','experiment/coffee_report_v3.py','experiment/coffee_protocol_v3.py','experiment/batch_inference.py']}}
    write_json(root/'plan.json',plan)
    status={'state':'running','completed_stages':[],'total_stages':10}
    def save():
        status['updated_utc']=datetime.now(timezone.utc).isoformat();write_json(status_path,status)
    def run(name,args):
        status.update(stage=name,log=str(root/f'{name}.log'));save();print('START '+name,flush=True)
        with Path(status['log']).open('w') as stream:
            result=subprocess.run([sys.executable,*args],stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            status.update(state='failed',exit_code=result.returncode);save();raise RuntimeError(name+' failed')
        status['completed_stages'].append(name);save();print('FINISH '+name,flush=True)
    for pilot_mode in [True,False]:
        for model in ['base','round3']:
            for method in ['structured','ported_optiguide_restricted']:
                name=f'{method}_{model}';folder=root/'pilot'/name if pilot_mode else root/name
                args=['-u','-m','experiment.coffee_run_v3','--method',method,'--output',str(folder),'--batch-size',str(batch)]
                if pilot_mode:args+=['--pilot']
                if model=='round3':args+=['--adapter',adapter]
                run(('pilot_' if pilot_mode else '')+name,args)
        if pilot_mode:
            gates=[]
            for model in ['base','round3']:
                for method in ['structured','ported_optiguide_restricted']:
                    name=f'{method}_{model}';s=json.loads((root/'pilot'/name/'summary.json').read_text())
                    assert s['complete']
                    gates.append({'run':name,'first_executable':s['first']['executable_rate'],
                        'final_executable':s['final']['executable_rate'],
                        'passed':s['first']['executable_rate']>=0.8 and s['final']['executable_rate']>=0.9})
            write_json(root/'protocol_gate.json',gates);status['completed_stages'].append('protocol_gate');save()
            if not all(x['passed'] for x in gates):
                status.update(state='stopped_protocol_gate',stage='protocol_review_required',
                    note='Full evaluation not launched. Inspect pilot protocol failures; do not report a full comparison.')
                save();print(status['note'],flush=True);return
    run('report',['-m','experiment.coffee_report_v3'])
    status.update(state='completed',stage='report_saved');save()
    print('Cloud v3 matrix completed. Models unchanged; exploratory post-audit evidence only.',flush=True)


if __name__=='__main__':main()
