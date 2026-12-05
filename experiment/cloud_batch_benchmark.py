"""Measure actual decoding throughput, without scoring or training models."""
from datetime import datetime,timezone
import json
from pathlib import Path
import statistics
import subprocess
import threading
import time
from .batch_inference import generate_batch
from .coffee_run_v2 import STRUCTURED_SYSTEM,PYTHON_CONTRACT
from .coffee_run import official_prompts,MEANING
from .coffee_reference import BASE
from .io import read_jsonl,write_json,digest


def main():
    out=Path('results/cloud_batch_benchmark_v1')
    if (out/'status.json').exists():raise FileExistsError('Batch benchmark already exists.')
    status={'state':'running','stage':'load_base'};write_json(out/'status.json',status)
    config=json.loads(Path('configs/strong_prompt.json').read_text())
    cases=read_jsonl('data/coffee_protocol_pilot_v2.jsonl')[:8]
    source=(BASE/'benchmark/application/coffee_pyomo.py').read_text().split('\nsolver = SolverFactory')[0]
    prompts=official_prompts()
    systems={'structured':STRUCTURED_SYSTEM+MEANING+'\nMODEL SOURCE:\n'+source+'\nOriginal optimum: 2470.',
             'python':prompts['WRITER_SYSTEM_MSG'].format(solver_software='pyomo',source_code=source,doc_str='',example_qa='',execution_result='Original optimum: 2470.')+'\n'+MEANING+'\n'+PYTHON_CONTRACT}
    write_json(out/'plan.json',{'purpose':'actual greedy inference throughput only; no accuracy selection or training',
        'batch_sizes':[1,4,8],'cases_sha256':digest(cases),'n_cases':len(cases),'max_new_tokens':384,
        'selection':'highest combined output-token throughput over both prompt styles; raw output differences recorded',
        'note':'Representative protocol-v2 prompts; subsequent v3 pilot independently checks execution coverage.'})
    from .model import load,environment
    import torch
    model,tokenizer=load(config['model_id'],config['revision'],True)
    records=[]
    for batch in [1,4,8]:
        for style,system in systems.items():
            status.update(stage=f'batch_{batch}_{style}');write_json(out/'status.json',status)
            conversations=[[{'role':'system','content':system},{'role':'user','content':x['QUESTION']}] for x in cases]
            generate_batch(model,tokenizer,conversations[:batch],max_new_tokens=2)
            torch.cuda.reset_peak_memory_stats();samples=[];stop=threading.Event()
            def monitor():
                while not stop.is_set():
                    response=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True)
                    try:samples.append([float(x.strip()) for x in response.stdout.strip().split(',')])
                    except ValueError:pass
                    stop.wait(0.5)
            thread=threading.Thread(target=monitor,daemon=True);thread.start()
            started=time.perf_counter();outputs=[];error=None
            try:
                torch.manual_seed(config['seed'])
                for i in range(0,len(conversations),batch):outputs.extend(generate_batch(model,tokenizer,conversations[i:i+batch],384))
            except torch.cuda.OutOfMemoryError:
                error='CUDA out of memory';torch.cuda.empty_cache()
            finally:stop.set();thread.join(timeout=3)
            wall=time.perf_counter()-started
            tokens=sum(x[1]['output_tokens'] for x in outputs)
            record={'batch_size':batch,'style':style,'n':len(outputs),'wall_seconds':wall,'output_tokens':tokens,
                'output_tokens_per_second':tokens/wall if wall else 0,'error':error,
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'mean_gpu_utilization':statistics.mean(x[0] for x in samples) if samples else None,
                'max_gpu_utilization':max((x[0] for x in samples),default=None),
                'gpu_samples':samples,'outputs':[x[0] for x in outputs]}
            records.append(record);write_json(out/'measurements.json',records)
            print(json.dumps({k:v for k,v in record.items() if k not in {'outputs','gpu_samples'}}),flush=True)
    candidates=[]
    for batch in [1,4,8]:
        chosen=[x for x in records if x['batch_size']==batch]
        if len(chosen)==2 and all(x['error'] is None and x['n']==len(cases) for x in chosen):
            candidates.append((sum(x['output_tokens'] for x in chosen)/sum(x['wall_seconds'] for x in chosen),batch))
    if not candidates:raise RuntimeError('No usable batch size.')
    throughput,batch=max(candidates)
    parity={}
    for style in systems:
        base=next(x for x in records if x['batch_size']==1 and x['style']==style)
        for r in records:
            if r['style']==style and r['error'] is None:
                parity[f'{style}_batch{r["batch_size"]}']=sum(a==b for a,b in zip(base['outputs'],r['outputs']))
    write_json(out/'selection.json',{'batch_size':batch,'combined_output_tokens_per_second':throughput,
        'raw_output_exact_matches_to_batch1':parity,'n_cases_per_style':len(cases),
        'warning':'Batch kernels can change greedy outputs; use same selected batch size for all four future runs and retain pilot gate.',
        'environment':environment()})
    status.update(state='completed',selected_batch_size=batch,updated_utc=datetime.now(timezone.utc).isoformat());write_json(out/'status.json',status)


if __name__=='__main__':main()
