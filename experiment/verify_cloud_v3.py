"""CPU verification of published raw outputs. Optional independent re-solving.

No LLM calls/training; historical safeguard decisions are kept. This verifies
archived results, not fresh model generation or original OptiGuide reproduction.
"""
import argparse
import concurrent.futures
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from .coffee_interface import BASE,canonical,expected_operation
from .coffee_run import match_answer,summarize
from .io import read_jsonl,digest,write_json


def resolve(task):
    try:
        r=subprocess.run([sys.executable,'-m','experiment.coffee_interface_v3'],input=json.dumps(task),
            text=True,encoding='utf-8',capture_output=True,timeout=40)
        if r.returncode:raise RuntimeError(r.stderr[-800:])
        return json.loads(r.stdout)
    except Exception as exc:return {'executable':False,'error':f'{type(exc).__name__}: {exc}'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--reexecute',action='store_true')
    p.add_argument('--output',default='results/cloud_v3_verification.json');a=p.parse_args()
    root=Path('results/external_coffee_v3_cloud');plan=json.loads((root/'plan.json').read_text())
    assert json.loads((root/'status.json').read_text())['state']=='completed'
    source_checks={}
    for name,expected in plan['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected
        source_checks[name]=expected
    questions=json.loads((BASE/'benchmark/QAs/coffee.benchmark.json').read_text())['questions']
    lookup={f'optiguide:coffee:{i:04d}':q for i,q in enumerate(questions)}
    runs={};tasks={};keys={};report={}
    for method in ['structured','ported_optiguide_restricted']:
        for model in ['base','round3']:
            name=f'{method}_{model}';folder=root/name;rows=read_jsonl(folder/'predictions.jsonl')
            metadata=json.loads((folder/'run.json').read_text());saved=json.loads((folder/'summary.json').read_text())
            assert metadata['questions_sha256']==digest(questions)
            assert metadata['batch_size']==plan['batch_size']
            assert saved['complete'] and len(rows)==len(lookup)==273
            assert {r['id'] for r in rows}==set(lookup)
            expected_order=list(lookup);assert [r['id'] for r in rows]==expected_order
            for row in rows:
                q=lookup[row['id']]
                guards=[c['raw'] for c in row['calls'] if c['role']=='safeguard']
                if method!='structured':assert len(guards)==len(row['attempts'])
                for index,attempt in enumerate(row['attempts']):
                    assert match_answer(attempt['execution'],q)==attempt['answer_match']
                    if method=='structured':
                        semantic=bool(attempt['execution'].get('executable')) and canonical(attempt['execution']['patch'])==canonical(expected_operation(q))
                        assert semantic==attempt['operation_match']
                    approved=method=='structured' or bool(re.fullmatch(r'SAFE[.!]?',guards[index].strip().upper()))
                    if not approved:assert not attempt['execution'].get('executable')
                    key=hashlib.sha256((method+'\0'+attempt['raw']).encode()).hexdigest()
                    keys[(name,row['id'],index)]=(key,approved)
                    if approved:tasks[key]={'method':method,'raw':attempt['raw']}
                assert row['first']==row['attempts'][0] and row['final']==row['attempts'][-1]
            computed=summarize(rows)
            for field in ['first','final','llm_calls','input_tokens','output_tokens','final_by_type']:assert computed[field]==saved[field]
            report[name]={'n':len(rows),'first_correct':round(saved['first']['answer_accuracy']*len(rows)),
                'final_correct':round(saved['final']['answer_accuracy']*len(rows)),
                'raw_sha256':hashlib.sha256((folder/'predictions.jsonl').read_bytes()).hexdigest()}
            runs[name]=rows
    verified={'kind':'archived_output_verification_not_fresh_inference','source_hashes':source_checks,
        'runs':report,'new_llm_calls':0,'new_training':False,'independent_resolving':a.reexecute,
        'created_utc':datetime.now(timezone.utc).isoformat()}
    if a.reexecute:
        cache={}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures={pool.submit(resolve,task):key for key,task in tasks.items()}
            for future in concurrent.futures.as_completed(futures):
                cache[futures[future]]=future.result()
                if len(cache)%100==0:print(f'Independently solved {len(cache)}/{len(tasks)} outputs',flush=True)
        mismatches=[]
        for name,rows in runs.items():
            for row in rows:
                q=lookup[row['id']]
                for index,attempt in enumerate(row['attempts']):
                    key,approved=keys[(name,row['id'],index)]
                    execution=cache[key] if approved else {'executable':False}
                    if bool(execution.get('executable'))!=bool(attempt['execution'].get('executable')) or match_answer(execution,q)!=attempt['answer_match']:
                        mismatches.append({'run':name,'id':row['id'],'attempt':index,'reexecuted':execution})
        verified['independent_unique_outputs']=len(cache);verified['mismatches']=mismatches
        if mismatches:
            verified['verified']=False;write_json(a.output,verified);raise SystemExit('Independent execution mismatch; inspect verification output.')
    verified['verified']=True;write_json(a.output,verified)
    print(json.dumps(verified,indent=2),flush=True)


if __name__=='__main__':main()
