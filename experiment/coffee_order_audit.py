"""Fixed-output sensitivity audit for unordered host entity lists.

No generation/repair policy is rerun and no published score is overwritten.
"""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from .io import read_jsonl,write_json,digest
from .coffee_interface import BASE
from .coffee_interface_v3 import normalize_python
from .coffee_run import match_answer

ROOT=Path('results/transfer_audit_v1')
SEEDS=list(range(8))


def batch(seed,tasks):
    code="import sys,json\nfrom experiment.coffee_interface_v3 import execute_request\ntasks=json.loads(sys.stdin.read())\nprint(json.dumps({k:execute_request(v) for k,v in tasks.items()}))\n"
    env=os.environ.copy();env['PYTHONHASHSEED']=str(seed)
    result=subprocess.run([sys.executable,'-c',code],input=json.dumps(tasks),text=True,encoding='utf-8',
        capture_output=True,env=env,timeout=180)
    if result.returncode:raise RuntimeError(result.stderr[-1500:])
    return seed,json.loads(result.stdout.splitlines()[-1])


def main():
    plan=json.loads((ROOT/'plan.json').read_text());questions=json.loads((BASE/'benchmark/QAs/coffee.benchmark.json').read_text())['questions']
    tasks={};bindings={};runs={}
    for model in ['base','round3','ordinary','paired']:
        name=f'coffee_ported_optiguide_restricted_{model}';folder=ROOT/name
        if not folder.exists():folder=Path('results/external_coffee_v3_cloud')/f'ported_optiguide_restricted_{model}'
        rows=read_jsonl(folder/'predictions.jsonl');runs[model]=rows
        for r in rows:
            guards=[c['raw'] for c in r['calls'] if c['role']=='safeguard']
            for i,a in enumerate(r['attempts']):
                key=None
                if re.fullmatch(r'SAFE[.!]?',guards[i].strip().upper()):
                    try:
                        normalized,_=normalize_python(a['raw']);key=hashlib.sha256(normalized.encode()).hexdigest()
                        tasks.setdefault(key,{'method':'ported_optiguide_restricted','raw':a['raw']})
                    except (ValueError,SyntaxError,TypeError):assert not a['execution'].get('executable')
                bindings[(model,r['id'],i)]=key
    results={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(batch,s,tasks) for s in SEEDS]
        for f in concurrent.futures.as_completed(futures):
            seed,records=f.result();results[seed]=records;print(f'Hash seed {seed}: {len(records)} normalized Python snippets',flush=True)
    summary=[];variable=[]
    for model,rows in runs.items():
        counts=[];execs=[]
        for seed in SEEDS:
            correct=0;executable=0
            for r in rows:
                key=bindings[(model,r['id'],len(r['attempts'])-1)]
                execution=results[seed][key] if key is not None else {'executable':False}
                correct+=match_answer(execution,questions[int(r['id'].rsplit(':',1)[1])]);executable+=bool(execution.get('executable'))
            counts.append(correct);execs.append(executable)
        summary.append({'model':model,'archived_final_correct':sum(r['final']['answer_match'] for r in rows),
            'seeds':SEEDS,'fixed_output_final_correct_by_seed':counts,'fixed_output_executable_by_seed':execs,
            'observed_accuracy_count_range':[min(counts),max(counts)]})
        for r in rows:
            for index,a in enumerate(r['attempts']):
                key=bindings[(model,r['id'],index)]
                if key is None:continue
                vals=[results[s][key] for s in SEEDS]
                signatures={(bool(v.get('executable')),v.get('status'),v.get('objective')) for v in vals}
                if len(signatures)>1:
                    q=questions[int(r['id'].rsplit(':',1)[1])]
                    variable.append({'model':model,'id':r['id'],'attempt':index,'is_final':index==len(r['attempts'])-1,
                        'archived_execution':a['execution'],'by_seed':[{k:v.get(k) for k in ['executable','status','objective']} for v in vals],
                        'answer_match_by_seed':[match_answer(v,q) for v in vals]})
    strict_path=ROOT/'tables/independent_coffee_execution.json';strict=json.loads(strict_path.read_text())
    review=[];blocking=[]
    for x in strict['mismatches']:
        model=x['run'].removeprefix('coffee_ported_optiguide_restricted_')
        row=next(r for r in runs[model] if r['id']==x['id']);old=row['attempts'][x['attempt']];q=questions[int(x['id'].rsplit(':',1)[1])]
        score_same=match_answer(x['fresh'],q)==old['answer_match']
        executable_same=bool(x['fresh'].get('executable'))==bool(old['execution'].get('executable'))
        item={**x,'cached_execution':old['execution'],'answer_match_same':score_same,'executable_same':executable_same}
        (review if score_same and executable_same else blocking).append(item)
    write_json(ROOT/'tables/hash_seed_audit.json',{'kind':'posthoc_fixed_output_order_sensitivity','seeds':SEEDS,'unique_normalized_snippets':len(tasks),
        'executor_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in plan['source_sha256'] if 'coffee' in p},
        'source_model_sha256':hashlib.sha256((BASE/'benchmark/application/coffee_pyomo.py').read_bytes()).hexdigest(),
        'summary':summary,'variable_executions':variable,
        'limitation':'Eight chosen seeds are not exhaustive; fixed archived guard/repair decisions retained, not full interaction regeneration.'})
    write_json(ROOT/'tables/numeric_replay_review.json',{'strict_record_sha256':hashlib.sha256(strict_path.read_bytes()).hexdigest(),
        'fingerprint':strict['fingerprint'],'reviewed_numeric_variations':review,'blocking_mismatches':blocking,
        'answer_and_execution_agree_for_all':not blocking,'hash_seed_audit':'hash_seed_audit.json',
        'explanation':'Host entity lists originate from sets; invalid generated loops overwrite the same Pyomo component, so the last surviving constraint can depend on hash order.'})
    print(json.dumps({'summary':summary,'variable_attempts':len(variable),'numeric_only_strict_mismatches':len(review),'blocking':len(blocking)},indent=2))


if __name__=='__main__':main()
