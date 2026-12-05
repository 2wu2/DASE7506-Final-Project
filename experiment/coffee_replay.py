"""Post-hoc rescoring of frozen raw answers. No LLM calls or weight changes.

Previously recorded safeguard decisions are preserved. Old repair answers were
conditioned on old errors: this is sensitivity analysis, not a fresh pipeline.
"""
import concurrent.futures
import argparse
from collections import Counter
from datetime import datetime,timezone
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from .coffee_interface import BASE,canonical,expected_operation
from .coffee_run import match_answer
from .io import read_jsonl,write_json,write_jsonl,digest


def error_category(result,answer_match,operation_match=None):
    if result.get('executable'):
        if answer_match and operation_match is False:return 'answer_match_but_wrong_structured_operation'
        return 'answer_match' if answer_match else 'executed_answer_mismatch'
    message=result.get('error','')
    if message=='Safeguard did not approve snippet.':return 'llm_safeguard_rejection'
    if 'Timeout' in message:return 'execution_timeout'
    if 'JSONDecodeError' in message:return 'invalid_json_syntax'
    if 'SyntaxError' in message:return 'invalid_python_syntax'
    if 'one complete Python Markdown block' in message:return 'ambiguous_or_incomplete_code_block'
    if 'KeyError:' in message or any(x in message for x in ['Unknown supplier','Unknown roastery','Unknown cafe']):return 'invalid_model_reference'
    if any(x in message for x in ['Unsupported','supported only','Private names','Only data dictionary','Loops may','Protected loop','Data key must']):return 'restricted_executor_rejection'
    if result.get('error_stage')=='normalization':return 'output_contract_or_restriction_error'
    return 'execution_or_modeling_error'


def run_worker(task):
    start=time.perf_counter()
    try:
        result=subprocess.run([sys.executable,'-m','experiment.coffee_interface_v2'],
            input=json.dumps(task),text=True,encoding='utf-8',capture_output=True,timeout=40)
        if result.returncode:raise RuntimeError(result.stderr[-1200:])
        execution=json.loads(result.stdout)
    except Exception as exc:
        execution={'executable':False,'error':f'{type(exc).__name__}: {exc}','error_stage':'worker_execution'}
    execution['replay_executor_seconds']=time.perf_counter()-start
    return execution


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='results/external_coffee_replay_v2')
    args=parser.parse_args()
    original=Path('results/external_coffee_v1');out=Path(args.output)
    status_path=out/'status.json'
    if status_path.exists():raise FileExistsError('Replay already exists; do not overwrite evidence.')
    original_plan=json.loads((original/'plan.json').read_text())
    assert hashlib.sha256(Path('experiment/coffee_interface.py').read_bytes()).hexdigest()==original_plan['source_sha256']['experiment/coffee_interface.py']
    qs=json.loads((BASE/'benchmark/QAs/coffee.benchmark.json').read_text())['questions']
    questions={f'optiguide:coffee:{i:04d}':q for i,q in enumerate(qs)}
    runs={};tasks={};attempt_keys={};source_hashes={}
    for method in ['structured','ported_optiguide_restricted']:
        for model in ['base','round3']:
            name=f'{method}_{model}';p=original/name/'predictions.jsonl'
            rows=read_jsonl(p);assert len(rows)==len(questions)==273
            assert json.loads((original/name/'summary.json').read_text())['complete']
            assert json.loads((original/name/'run.json').read_text())['questions_sha256']==digest(qs)
            source_hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();runs[name]=rows
            for row in rows:
                guards=[c['raw'] for c in row['calls'] if c['role']=='safeguard']
                if method!='structured':assert len(guards)==len(row['attempts'])
                for i,attempt in enumerate(row['attempts']):
                    approved=method=='structured' or bool(re.fullmatch(r'SAFE[.!]?',guards[i].strip().upper()))
                    key=hashlib.sha256((method+'\0'+attempt['raw']).encode()).hexdigest()
                    attempt_keys[(name,row['id'],i)]=(key,approved)
                    if approved:tasks[key]={'method':method,'raw':attempt['raw']}
    plan={'created_utc':datetime.now(timezone.utc).isoformat(),'kind':'post_hoc_raw_output_rescoring_sensitivity_analysis',
        'raw_source_sha256':source_hashes,'n_questions_per_run':273,'n_runs':4,'unique_approved_raw_outputs':len(tasks),
        'executor_source_sha256':hashlib.sha256(Path('experiment/coffee_interface_v2.py').read_bytes()).hexdigest(),
        'rules':['Accept canonical wrapper, bare operation, singleton list or singleton operations object.',
                 'Expand += -= *= /= on known data dictionary entries; preserve operands and values.',
                 'Extract exactly one complete Python block from Markdown; reject multiple/incomplete blocks.',
                 'Do not repair invalid syntax, delete solve/print statements, or relax v1 execution allowlist.',
                 'Retain original safeguard approvals and original repair texts.',
                 'Earliest-executable policy stops on executable output, never chooses using reference correctness.'],
        'new_llm_calls':0,'new_training':False,
        'limitation':'Post-hoc rules motivated by observed format failures. Old repair trajectories do not represent a new end-to-end evaluation.'}
    write_json(out/'plan.json',plan)
    status={'state':'running','stage':'replay_unique_outputs','completed_unique_outputs':0,'expected_unique_outputs':len(tasks)}
    write_json(status_path,status)
    cache={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(run_worker,task):key for key,task in tasks.items()}
        for future in concurrent.futures.as_completed(futures):
            key=futures[future];cache[key]=future.result()
            with (out/'execution_cache.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps({'key':key,'execution':cache[key]})+'\n')
            status['completed_unique_outputs']=len(cache);write_json(status_path,status)
            if len(cache)%50==0:print(f'Replayed {len(cache)}/{len(tasks)} unique outputs',flush=True)
    table=[];categories=[];transitions=Counter()
    for name,rows in runs.items():
        method='structured' if name.startswith('structured_') else 'ported_optiguide_restricted'
        audited=[]
        for row in rows:
            q=questions[row['id']];attempts=[]
            for i,attempt in enumerate(row['attempts']):
                key,approved=attempt_keys[(name,row['id'],i)]
                execution=cache[key] if approved else {'executable':False,'error':'Safeguard did not approve snippet.','error_stage':'preserved_safeguard'}
                answer=match_answer(execution,q)
                operation=None
                if method=='structured':operation=execution.get('executable',False) and canonical(execution['patch'])==canonical(expected_operation(q))
                category=error_category(execution,answer,operation)
                old_category=error_category(attempt['execution'],attempt['answer_match'],attempt['operation_match'])
                transitions[(name,old_category,category)]+=1
                attempts.append({'attempt_index':i,'raw_sha256':hashlib.sha256(attempt['raw'].encode()).hexdigest(),
                    'guard_approved':approved,'execution':execution,'answer_match':answer,'operation_match':operation,'category':category})
            earliest=next((a for a in attempts if a['execution'].get('executable')),attempts[-1])
            audited.append({'id':row['id'],'family_id':row['family_id'],'type':row['type'],'attempts':attempts,
                'first':attempts[0],'saved_final':attempts[-1],'earliest_executable_saved':earliest})
        write_jsonl(out/name/'predictions.jsonl',audited)
        summary={'run':name,'n':len(rows),
            'original_first_answer_accuracy':sum(r['first']['answer_match'] for r in rows)/len(rows),
            'replayed_first_answer_accuracy':sum(r['first']['answer_match'] for r in audited)/len(rows),
            'original_final_answer_accuracy':sum(r['final']['answer_match'] for r in rows)/len(rows),
            'replayed_saved_final_answer_accuracy':sum(r['saved_final']['answer_match'] for r in audited)/len(rows),
            'earliest_executable_saved_answer_accuracy':sum(r['earliest_executable_saved']['answer_match'] for r in audited)/len(rows),
            'first_executable_rate':sum(r['first']['execution'].get('executable',False) for r in audited)/len(rows),
            'new_llm_calls':0}
        for label in ['first','saved_final','earliest_executable_saved']:
            counts=Counter(x[label]['category'] for x in audited)
            for category,n in sorted(counts.items()):categories.append({'run':name,'saved_attempt_policy':label,'category':category,'n':n})
            values=[x[label]['operation_match'] for x in audited if x[label]['operation_match'] is not None]
            if values:summary[label+'_operation_accuracy']=sum(values)/len(values)
        write_json(out/name/'summary.json',summary);table.append(summary)
    def csv_file(name,rows):
        fields=list(dict.fromkeys(k for row in rows for k in row))
        with (out/name).open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    csv_file('results.csv',table);csv_file('error_categories.csv',categories)
    csv_file('error_transitions.csv',[{'run':run,'original_category':before,'replayed_category':after,'n':n} for (run,before,after),n in sorted(transitions.items())])
    from .coffee_patterns import save as save_patterns
    save_patterns(out/'raw_output_patterns.csv')
    status.update(state='completed',stage='reports_saved',new_llm_calls=0);write_json(status_path,status)
    print(json.dumps(table,indent=2),flush=True)


if __name__=='__main__':main()
