"""New interaction under corrected protocol; separate from post-hoc replay/v1.

This is an exploratory post-audit evaluation, never a new blind benchmark or
native OptiGuide reproduction. Models are frozen; no external training occurs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from .coffee_interface import BASE,expected_operation,canonical,extract_python
from .coffee_run import official_prompts,match_answer,summarize,MEANING
from .io import read_jsonl,write_json,digest

STRUCTURED_SYSTEM='''Return exactly ONE complete JSON object with this outer shape:
{"operations":[{"op":"scale_supply","supplier":"supplier2","factor":0.75}]}
The object above illustrates format only. Determine the actual operation and values from the user's question.
Allowed operation names and required fields (all names are literal schema keys):
scale_demand: op, cafe, coffee, factor. coffee is light, dark or both; multiply recorded demand by factor. Increase BY p percent means factor 1+p/100.
scale_supply: op, supplier, factor. Multiply recorded supply capacity by factor.
set_shipping_cost: op, supplier, roastery, value. Replace this lane's cost.
ban_supply_lane: op, supplier, roastery. Forbid this lane's flow.
exclusive_pair: op, roastery, cafe. Both directions: cafe buys only from this roastery AND roastery serves only this cafe.
roastery_only_serves: op, roastery, cafe. Roastery serves only this cafe, while the cafe can buy from other roasteries.
Use only the selected operation's fields, real entity names from the model, and finite nonnegative numeric values. Include the outer operations array. No explanations or Python.
'''
PYTHON_CONTRACT='''FINAL OUTPUT CONTRACT: output only the small amendment snippet in one Python code block. The host constructs and solves the model; you must NOT write solve calls, print calls, imports, functions or model creation.
For numeric data changes use the existing global dictionaries, before model construction. Data-entry +=, -=, *= and /= are accepted.
For added constraints use model.user_<name> = Constraint(expr=...) or model.user_constraints = ConstraintList() and model.user_constraints.add(...), after model construction.
Only iterate over the fixed lists suppliers, roasteries, cafes. Constraint, ConstraintList, sum and the existing data dictionaries' keys/items are supported. The host's execution restrictions reject other calls.
Format-only DATA example (do not copy the example values unless requested):
```python
capacity_in_supplier['supplier2'] *= 0.75
```
Format-only CONSTRAINT example (do not copy unless requested):
```python
model.user_lane = Constraint(expr=model.x['supplier3','roastery2'] == 0)
```
Choose one relevant amendment, not both examples. Stop immediately after its closing code fence. No solve or print is needed: the host will solve and score the amended model.
'''


def execute(method,raw):
    start=time.perf_counter()
    try:
        response=subprocess.run([sys.executable,'-m','experiment.coffee_interface_v2'],
            input=json.dumps({'method':method,'raw':raw}),text=True,encoding='utf-8',capture_output=True,timeout=40)
        if response.returncode:raise RuntimeError(response.stderr[-1000:])
        result=json.loads(response.stdout)
    except Exception as exc:result={'executable':False,'error':f'{type(exc).__name__}: {exc}'}
    return {**result,'executor_seconds':time.perf_counter()-start}


def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['structured','ported_optiguide_restricted'],required=True)
    p.add_argument('--adapter');p.add_argument('--output',required=True);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    out=Path(a.output)
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use a fresh v2 result directory.')
    prompts=official_prompts()
    # Same model information for both interfaces, without the host's solve/print
    # footer that previously encouraged forbidden orchestration in amendments.
    source=(BASE/'benchmark/application/coffee_pyomo.py').read_text().split('\nsolver = SolverFactory')[0]
    if a.method=='structured':system=STRUCTURED_SYSTEM+MEANING+'\nMODEL SOURCE:\n'+source+'\nOriginal optimal objective: 2470.'
    else:system=prompts['WRITER_SYSTEM_MSG'].format(solver_software='pyomo',source_code=source,doc_str='',example_qa='',execution_result='Original optimal objective: 2470.')+'\n'+MEANING+'\n'+PYTHON_CONTRACT
    questions=read_jsonl('data/coffee_protocol_pilot_v2.jsonl') if a.pilot else json.loads((BASE/'benchmark/QAs/coffee.benchmark.json').read_text())['questions']
    config=json.loads(Path('configs/strong_prompt.json').read_text())
    metadata={'method':a.method,'adapter':a.adapter,'config':config,'protocol':'coffee_v2_fresh_interaction_post_audit',
        'pilot':a.pilot,'system_prompt':system,'questions_sha256':digest(questions),'n':len(questions),
        'max_repairs':1,'original_optiguide_full_reproduction':False,
        'changes':'corrected normalization; complete format contract; same mathematical source without host solve/print footer',
        'warning':'Post-audit exploratory evaluation; public test has already been inspected, not new blind evidence.'}
    write_json(out/'run.json',metadata)
    from .model import load,generate,environment
    import torch
    torch.manual_seed(config['seed']);model,tokenizer=load(config['model_id'],config['revision'],True,a.adapter)
    metadata['environment']=environment();write_json(out/'run.json',metadata)
    rows=[]
    for i,q in enumerate(questions):
        context=[{'role':'system','content':system},{'role':'user','content':q['QUESTION']}]
        calls=[];attempts=[]
        for retry in range(2):
            raw,usage=generate(model,tokenizer,context,config['max_new_tokens']);calls.append({'role':'writer','raw':raw,'usage':usage})
            execution=None
            if a.method!='structured':
                guard_context=[{'role':'system','content':prompts['SAFEGUARD_SYSTEM_MSG'].format(source_code=source)},
                    {'role':'user','content':prompts['SAFEGUARD_PROMPT'].format(code=extract_python(raw))}]
                guard,gusage=generate(model,tokenizer,guard_context,16);calls.append({'role':'safeguard','raw':guard,'usage':gusage})
                if not re.fullmatch(r'SAFE[.!]?',guard.strip().upper()):execution={'executable':False,'error':'Safeguard did not approve snippet.'}
            if execution is None:execution=execute(a.method,raw)
            operation=None
            if a.method=='structured':operation=bool(execution.get('executable')) and canonical(execution['patch'])==canonical(expected_operation(q))
            outcome={'raw':raw,'execution':execution,'answer_match':match_answer(execution,q),'operation_match':operation};attempts.append(outcome)
            if execution.get('executable') or retry==1:break
            error=execution.get('error','Execution failed.')
            requirement='Return only a corrected complete JSON object with the operations array.' if a.method=='structured' else 'Return only a corrected amendment-only Python code block. No solve or print calls; the host handles solving.'
            feedback='Execution/format error: '+error+'\n'+requirement
            context.extend([{'role':'assistant','content':raw},{'role':'user','content':feedback}])
        row={'id':q.get('pilot_id',f'optiguide:coffee:{i:04d}'),'family_id':q['raw_question_hash'],'type':q['TYPE'],
            'first':attempts[0],'final':attempts[-1],'attempts':attempts,'calls':calls}
        rows.append(row)
        with (out/'predictions.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row)+'\n')
        write_json(out/'summary.json',{'complete':len(rows)==len(questions),'completed':len(rows),'expected':len(questions),**summarize(rows)})
        print(f'{i+1}/{len(questions)} executable={execution.get("executable",False)} answer_match={outcome["answer_match"]}',flush=True)


if __name__=='__main__':main()
