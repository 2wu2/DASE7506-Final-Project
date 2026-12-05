"""Batched v3 interactions with CPU execution overlap. Models stay frozen."""
import argparse
import concurrent.futures
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from .batch_inference import generate_batch
from .coffee_protocol_v3 import system_prompt
from .coffee_interface import BASE,expected_operation,canonical,extract_python
from .coffee_run import match_answer,summarize
from .io import read_jsonl,write_json,digest


def execute(method,raw):
    start=time.perf_counter()
    try:
        result=subprocess.run([sys.executable,'-m','experiment.coffee_interface_v3'],
            input=json.dumps({'method':method,'raw':raw}),text=True,encoding='utf-8',capture_output=True,timeout=40)
        if result.returncode:raise RuntimeError(result.stderr[-1000:])
        execution=json.loads(result.stdout)
    except Exception as exc:execution={'executable':False,'error':f'{type(exc).__name__}: {exc}'}
    return {**execution,'executor_seconds':time.perf_counter()-start}


def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['structured','ported_optiguide_restricted'],required=True)
    p.add_argument('--adapter');p.add_argument('--output',required=True);p.add_argument('--pilot',action='store_true')
    p.add_argument('--batch-size',type=int,default=8);args=p.parse_args()
    if args.batch_size<1:raise ValueError('Positive batch size required.')
    out=Path(args.output)
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use a new v3 result directory.')
    config=json.loads(Path('configs/strong_prompt.json').read_text())
    questions=read_jsonl('data/coffee_protocol_pilot_v2.jsonl') if args.pilot else json.loads((BASE/'benchmark/QAs/coffee.benchmark.json').read_text())['questions']
    system,source,prompts=system_prompt(args.method)
    metadata={'method':args.method,'adapter':args.adapter,'config':config,'protocol':'v3_batched_post_audit',
        'pilot':args.pilot,'batch_size':args.batch_size,'cpu_executor_workers':4,'system_prompt':system,
        'public_source_sha256':hashlib.sha256(source.encode()).hexdigest(),'questions_sha256':digest(questions),
        'n':len(questions),'max_repairs':1,'original_optiguide_full_reproduction':False,
        'limits':'Fixed dictionaries and boolean filters added; imports/IO/private names/solve/print remain restricted.',
        'batch_timing':'Per-case generation seconds equally allocate shared batch time; not individual latency.',
        'warning':'Post-audit calibrated evaluation of reused public data, not new blind evidence.'}
    write_json(out/'run.json',metadata)
    from .model import load,environment
    import torch
    torch.manual_seed(config['seed']);model,tokenizer=load(config['model_id'],config['revision'],True,args.adapter)
    metadata['environment']=environment();write_json(out/'run.json',metadata)
    contexts=[[{'role':'system','content':system},{'role':'user','content':q['QUESTION']}] for q in questions]
    attempts=[[] for _ in questions];calls=[[] for _ in questions];gpu_samples=[];stop=threading.Event()
    progress={'state':'running','phase':'first_generation','first_generated':0,'repairs_generated':0,'expected':len(questions)}
    def save_progress():
        progress['updated_utc']=datetime.now(timezone.utc).isoformat();write_json(out/'progress.json',progress)
    def sample_gpu():
        while not stop.is_set():
            r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True)
            try:gpu_samples.append({'phase':progress['phase'],'gpu_percent':float(r.stdout.split(',')[0]),'memory_MiB':float(r.stdout.split(',')[1])})
            except (ValueError,IndexError):pass
            stop.wait(1)
    monitor=threading.Thread(target=sample_gpu,daemon=True);monitor.start();started=time.perf_counter()
    def record_call(index,role,raw,usage,phase):
        call={'role':role,'raw':raw,'usage':usage};calls[index].append(call)
        with (out/'generation_calls.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps({'case_index':index,'phase':phase,**call})+'\n')
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for phase in ['first','repair']:
                ids=list(range(len(questions))) if phase=='first' else [i for i in range(len(questions)) if not attempts[i][0]['execution'].get('executable')]
                progress.update(phase=phase+'_generation',repair_expected=len(ids) if phase=='repair' else None);save_progress()
                jobs={}
                for start in range(0,len(ids),args.batch_size):
                    batch_ids=ids[start:start+args.batch_size];batch_context=[]
                    for i in batch_ids:
                        if phase=='first':context=contexts[i]
                        else:
                            first=attempts[i][0]
                            instruction='Return only one corrected bare JSON operation object.' if args.method=='structured' else 'Return only one corrected Python amendment code block. Do not solve, print, import or recreate the model.'
                            context=contexts[i]+[{'role':'assistant','content':first['raw']},{'role':'user','content':'Execution/format error: '+first['execution'].get('error','Execution failed.')+'\n'+instruction}]
                        batch_context.append(context)
                    generated=generate_batch(model,tokenizer,batch_context,config['max_new_tokens'])
                    for i,(raw,usage) in zip(batch_ids,generated):record_call(i,'writer',raw,usage,phase)
                    approved=[True]*len(batch_ids)
                    if args.method!='structured':
                        guard_contexts=[[{'role':'system','content':prompts['SAFEGUARD_SYSTEM_MSG'].format(source_code=source)},
                            {'role':'user','content':prompts['SAFEGUARD_PROMPT'].format(code=extract_python(raw))}] for raw,_ in generated]
                        guards=generate_batch(model,tokenizer,guard_contexts,16)
                        for j,(i,(guard,usage)) in enumerate(zip(batch_ids,guards)):
                            record_call(i,'safeguard',guard,usage,phase);approved[j]=bool(re.fullmatch(r'SAFE[.!]?',guard.strip().upper()))
                    for i,(raw,_),allowed in zip(batch_ids,generated,approved):
                        if allowed:future=pool.submit(execute,args.method,raw)
                        else:
                            future=concurrent.futures.Future();future.set_result({'executable':False,'error':'Safeguard did not approve snippet.'})
                        jobs[future]=(i,raw)
                    progress['first_generated' if phase=='first' else 'repairs_generated']+=len(batch_ids);save_progress()
                    print(f'{phase}: generated {start+len(batch_ids)}/{len(ids)} cases',flush=True)
                progress['phase']=phase+'_execution_completion';save_progress()
                for future in concurrent.futures.as_completed(jobs):
                    i,raw=jobs[future];execution=future.result();operation=None
                    if args.method=='structured':operation=bool(execution.get('executable')) and canonical(execution['patch'])==canonical(expected_operation(questions[i]))
                    attempts[i].append({'raw':raw,'execution':execution,'answer_match':match_answer(execution,questions[i]),'operation_match':operation})
        rows=[]
        for i,q in enumerate(questions):
            row={'id':q.get('pilot_id',f'optiguide:coffee:{i:04d}'),'family_id':q['raw_question_hash'],'type':q['TYPE'],
                'first':attempts[i][0],'final':attempts[i][-1],'attempts':attempts[i],'calls':calls[i]}
            rows.append(row)
            with (out/'predictions.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row)+'\n')
        summary={'complete':True,'completed':len(rows),'expected':len(rows),**summarize(rows),
            'inference_pipeline_wall_seconds':time.perf_counter()-started}
        write_json(out/'summary.json',summary);progress.update(state='completed',phase='results_saved');save_progress()
    finally:
        stop.set();monitor.join(timeout=3)
        write_json(out/'gpu_telemetry.json',{'samples':gpu_samples,
            'mean_gpu_utilization':sum(x['gpu_percent'] for x in gpu_samples)/len(gpu_samples) if gpu_samples else None,
            'max_memory_MiB':max((x['memory_MiB'] for x in gpu_samples),default=None)})


if __name__=='__main__':main()
