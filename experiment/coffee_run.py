"""Full coffee evaluation. Explicitly ported/restricted, not native OptiGuide.

Private benchmark fields are accessed only by scoring after generation.
Repair uses execution errors, never the published answer or target operation.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from .coffee_interface import BASE,SCHEMA,expected_operation,canonical,extract_python
from .io import read_jsonl,write_json,digest

MEANING='For a question asking why a particular supplier is used for a roastery, evaluate the counterfactual that forbids that supplier-to-roastery lane. Preserve every unrelated coefficient and constraint.'
STRUCTURED='''Update the supplied coffee optimization model for the user's what-if question.
Return only {"operations":[one operation]}. No prose or Python.
Allowed operations and keys:
- {"op":"scale_demand","cafe":"cafe1","coffee":"light|dark|both","factor":1.2}: multiply the recorded demand(s) by factor. Increase BY p percent means factor=1+p/100.
- {"op":"scale_supply","supplier":"supplier1","factor":0.5}: multiply recorded supply capacity by factor.
- {"op":"set_shipping_cost","supplier":"supplier1","roastery":"roastery1","value":5}: replace this lane's per-unit shipping cost.
- {"op":"ban_supply_lane","supplier":"supplier1","roastery":"roastery1"}: forbid this supply lane.
- {"op":"exclusive_pair","roastery":"roastery1","cafe":"cafe1"}: the cafe only buys from that roastery AND that roastery only serves that cafe.
- {"op":"roastery_only_serves","roastery":"roastery1","cafe":"cafe1"}: that roastery only serves that cafe; the cafe can still buy elsewhere.
Use exactly the keys for the selected operation. Use actual names from the question, not example names. Include no other operation. Numerical values must be finite and nonnegative.
'''
PYTHON_RESTRICTIONS='''Execution interface for this port:
Return a single Python snippet, no imports, explanations, model creation or solve calls.
For DATA changes assign to the existing data dictionaries before model construction.
For CONSTRAINT changes use model.user_<name> = Constraint(expr=...) or
model.user_constraints = ConstraintList() followed by model.user_constraints.add(...).
The existing variables are model.x, model.y_light, model.y_dark (aliases x/y_light/y_dark also exist at the constraint insertion point).
Loops/generators may iterate over only the fixed lists suppliers, roasteries, cafes.
Only Constraint, ConstraintList and sum calls, plus the fixed data dictionaries' keys/items, are supported. No other function calls, IO, introspection or private identifiers.
'''


def official_prompts():
    source=(BASE/'optiguide/optiguide.py').read_text()
    names={'WRITER_SYSTEM_MSG','SAFEGUARD_SYSTEM_MSG','SAFEGUARD_PROMPT','DEBUG_PROMPT','CODE_PROMPT'}
    return {node.targets[0].id:ast.literal_eval(node.value) for node in ast.parse(source).body
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in names}


def execute(method,raw):
    start=time.perf_counter()
    try:
        response=subprocess.run([sys.executable,'-m','experiment.coffee_interface'],
            input=json.dumps({'method':method,'raw':raw}),text=True,encoding='utf-8',
            capture_output=True,timeout=40)
        if response.returncode:raise ValueError(response.stderr[-1200:])
        result=json.loads(response.stdout)
    except (subprocess.TimeoutExpired,ValueError) as exc:
        result={'executable':False,'error':f'{type(exc).__name__}: {exc}'}
    return {**result,'executor_seconds':time.perf_counter()-start}


def match_answer(result,question):
    if not result.get('executable'):return False
    target=question['GT EXEC RESULT']
    if isinstance(target,(int,float)):
        return result.get('status')=='optimal' and math.isclose(result['objective'],float(target),rel_tol=1e-6,abs_tol=1e-6)
    return str(target).startswith('infeasible') and result.get('status')=='infeasible'


def summarize(rows):
    result={'n':len(rows)}
    if not rows:return result
    for stage in ['first','final']:
        result[stage]={'answer_accuracy':sum(x[stage]['answer_match'] for x in rows)/len(rows),
            'executable_rate':sum(x[stage]['execution'].get('executable',False) for x in rows)/len(rows)}
        semantic=[x[stage]['operation_match'] for x in rows if x[stage]['operation_match'] is not None]
        result[stage]['structured_operation_accuracy']=sum(semantic)/len(semantic) if semantic else None
    result['llm_calls']=sum(len(x['calls']) for x in rows)
    result['generation_seconds']=sum(c['usage']['seconds'] for x in rows for c in x['calls'])
    result['input_tokens']=sum(c['usage']['input_tokens'] for x in rows for c in x['calls'])
    result['output_tokens']=sum(c['usage']['output_tokens'] for x in rows for c in x['calls'])
    result['final_by_type']={kind:{'n':sum(x['type']==kind for x in rows),
        'correct':sum(x['final']['answer_match'] for x in rows if x['type']==kind)} for kind in sorted({x['type'] for x in rows})}
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--method',choices=['structured','ported_optiguide_restricted'],required=True)
    p.add_argument('--adapter')
    p.add_argument('--output',required=True)
    a=p.parse_args()
    output=Path(a.output)
    if output.exists() and any(output.iterdir()):raise FileExistsError('Use a fresh external result directory.')
    prompts=official_prompts()
    source=(BASE/'benchmark/application/coffee_pyomo.py').read_text().replace("SolverFactory('glpk')","SolverFactory('highs')")
    if a.method=='structured':system=STRUCTURED+MEANING+'\n--- SOURCE CODE ---\n'+source+'\nOriginal optimal cost: 2470.'
    else:system=prompts['WRITER_SYSTEM_MSG'].format(solver_software='pyomo',source_code=source,doc_str='',example_qa='',execution_result='Optimization problem solved. The objective value is: 2470.')+'\n'+PYTHON_RESTRICTIONS+MEANING
    config=json.loads(Path('configs/strong_prompt.json').read_text())
    questions=json.loads((BASE/'benchmark/QAs/coffee.benchmark.json').read_text())['questions']
    metadata={'method':a.method,'adapter':a.adapter,'config':config,'system_prompt':system,
        'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'questions_sha256':digest(questions),
        'n':len(questions),'max_repairs':1,'execution':'restricted Python subset / Pyomo 6.9.5 / HiGHS 1.12.0',
        'original_optiguide_full_reproduction':False,'interpreter_stage_omitted':True,
        'baseline_note':'Original writer/safeguard/debug prompt templates, local Qwen driver, restricted executor; no AutoGen orchestration.'}
    write_json(output/'run.json',metadata)
    from .model import load,generate,environment
    import torch
    torch.manual_seed(config['seed'])
    model,tokenizer=load(config['model_id'],config['revision'],True,a.adapter)
    metadata['environment']=environment();write_json(output/'run.json',metadata)
    rows=[]
    for i,q in enumerate(questions):
        context=[{'role':'system','content':system},{'role':'user','content':q['QUESTION']+('\n'+prompts['CODE_PROMPT'] if a.method!='structured' else '')}]
        calls=[];attempts=[]
        for attempt in range(2):
            raw,usage=generate(model,tokenizer,context,config['max_new_tokens'])
            calls.append({'role':'writer','raw':raw,'usage':usage})
            execution=None
            if a.method!='structured':
                guard_context=[{'role':'system','content':prompts['SAFEGUARD_SYSTEM_MSG'].format(source_code=source)},
                    {'role':'user','content':prompts['SAFEGUARD_PROMPT'].format(code=extract_python(raw))}]
                guard,guard_usage=generate(model,tokenizer,guard_context,16)
                calls.append({'role':'safeguard','raw':guard,'usage':guard_usage})
                if not re.fullmatch(r'SAFE[.!]?',guard.strip().upper()):
                    execution={'executable':False,'error':'Safeguard did not approve snippet.'}
            if execution is None:execution=execute(a.method,raw)
            operation_match=None
            if a.method=='structured' and execution.get('executable'):
                operation_match=canonical(execution['patch'])==canonical(expected_operation(q))
            elif a.method=='structured':operation_match=False
            outcome={'raw':raw,'execution':execution,'answer_match':match_answer(execution,q),'operation_match':operation_match}
            attempts.append(outcome)
            # Successful but semantically wrong amendments receive no oracle feedback.
            if execution.get('executable') or attempt==1:break
            error=execution.get('error','Execution failed.')
            feedback=prompts['DEBUG_PROMPT'].format(error_type='ExecutionError',error_message=error) if a.method!='structured' else 'The returned amendment could not be compiled/executed: '+error+' Return a corrected JSON object using the stated schema.'
            context.extend([{'role':'assistant','content':raw},{'role':'user','content':feedback}])
        row={'id':f'optiguide:coffee:{i:04d}','family_id':q['raw_question_hash'],'type':q['TYPE'],
             'first':attempts[0],'final':attempts[-1],'attempts':attempts,'calls':calls}
        rows.append(row)
        with (output/'predictions.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row)+'\n')
        write_json(output/'summary.json',{'complete':len(rows)==len(questions),'completed':len(rows),'expected':len(questions),**summarize(rows)})
        print(f'{i+1}/{len(questions)} answer_match={row["final"]["answer_match"]}',flush=True)


if __name__=='__main__':main()
