"""Validate published coffee reference patches using official Pyomo + HiGHS.

This is solver/translation infrastructure validation, NOT an LLM score and NOT
an original OptiGuide reproduction. No generated Python is executed here.
"""
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time
from .io import write_json,write_jsonl

BASE=Path('external_benchmarks/optiguide/upstream/what-if')
DATA_MARKER='# OPTIGUIDE DATA CODE GOES HERE'
CONSTRAINT_MARKER='# OPTIGUIDE CONSTRAINT CODE GOES HERE'


def checked_reference(code):
    """Allow only the small expression language used by pinned reference patches.

This is a guard for published reference material, not an arbitrary-code sandbox.
Do not reuse as a claim of safety for model-generated programs.
"""
    tree=ast.parse(code)
    allowed={ast.Module,ast.Assign,ast.Expr,ast.For,ast.If,ast.Compare,ast.BinOp,
        ast.UnaryOp,ast.Subscript,ast.Constant,ast.Name,ast.Load,ast.Store,
        ast.Tuple,ast.List,ast.Attribute,ast.Call,ast.Add,ast.Sub,ast.Mult,ast.Div,
        ast.USub,ast.Eq,ast.NotEq,ast.GtE,ast.LtE,ast.Gt,ast.Lt}
    if len(list(ast.walk(tree)))>500:raise ValueError('Unexpected reference complexity')
    for node in ast.walk(tree):
        if type(node) not in allowed:raise ValueError(f'Unsupported reference syntax: {type(node).__name__}')
        if isinstance(node,ast.Name) and node.id.startswith('_'):raise ValueError('Private name')
        if isinstance(node,ast.Attribute) and ast.unparse(node)!='m.addConstr':raise ValueError('Unexpected attribute')
        if isinstance(node,ast.Call) and ast.unparse(node.func)!='m.addConstr':raise ValueError('Unexpected call')
    return compile(tree,'<pinned-official-reference>','exec')


def solve_reference(data_code='',constraint_code=''):
    from pyomo.environ import ConstraintList,SolverFactory,TerminationCondition
    source=(BASE/'benchmark/application/coffee_pyomo.py').read_text()
    before,tail=source.split(DATA_MARKER)
    middle,_=tail.split(CONSTRAINT_MARKER)
    env={}
    exec(compile(before,'<official-coffee-data>','exec'),env)
    if data_code:exec(checked_reference(data_code),env)
    # Construct the official variables, objective and constraints. The original
    # solve block is deliberately excluded; the same model is solved below.
    exec(compile(middle,'<official-coffee-model>','exec'),env)
    model=env['model']
    model.ReferenceExtraConstraints=ConstraintList()
    class ConstraintBridge:
        def addConstr(self,expression,*args):
            return model.ReferenceExtraConstraints.add(expression)
    env.update(m=ConstraintBridge(),x=model.x,y_light=model.y_light,y_dark=model.y_dark)
    if constraint_code:exec(checked_reference(constraint_code),env)
    solver=SolverFactory('highs')
    solver.options['threads']=1
    solver.options['time_limit']=30
    result=solver.solve(model,load_solutions=False)
    termination=result.solver.termination_condition
    if termination==TerminationCondition.optimal:
        model.solutions.load_from(result)
        return {'status':'optimal','objective':float(model.obj())}
    return {'status':str(termination),'objective':None}


def main():
    import importlib.metadata
    start=time.perf_counter()
    path=BASE/'benchmark/QAs/coffee.benchmark.json'
    questions=json.loads(path.read_text())['questions']
    baseline=solve_reference()
    rows=[]
    for i,q in enumerate(questions):
        try:
            result=solve_reference(q.get('DATA CODE',''),q.get('CONSTRAINT CODE',''))
            expected=q['GT EXEC RESULT']
            if isinstance(expected,(float,int)):
                match=result['status']=='optimal' and math.isclose(result['objective'],float(expected),rel_tol=1e-6,abs_tol=1e-6)
            else:
                # Compare infeasible status, not solver-dependent IIS text/order.
                match=str(expected).startswith('infeasible') and result['status']=='infeasible'
            row={'id':f'optiguide:coffee:{i:04d}','type':q['TYPE'],**result,'matches_published_reference':match}
        except Exception as exc:
            row={'id':f'optiguide:coffee:{i:04d}','type':q['TYPE'],
                 'status':'error','error':str(exc),'matches_published_reference':False}
        rows.append(row)
    out=Path('results/external_coffee_reference')
    write_jsonl(out/'reference_checks.jsonl',rows)
    summary={'kind':'solver_port_reference_check_NOT_LLM_evaluation',
        'implementation':'official coffee_pyomo.py model; Gurobi addConstr reference expressions bridged to Pyomo ConstraintList; HiGHS solver',
        'official_pyomo_source_sha256':hashlib.sha256((BASE/'benchmark/application/coffee_pyomo.py').read_bytes()).hexdigest(),
        'official_qa_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'baseline':baseline,'n':len(rows),'reference_matches':sum(x['matches_published_reference'] for x in rows),
        'status_counts':dict(Counter(x['status'] for x in rows)),
        'by_type':{k:{'n':sum(x['type']==k for x in rows),'matches':sum(x['matches_published_reference'] for x in rows if x['type']==k)} for k in sorted({x['type'] for x in rows})},
        'seconds':time.perf_counter()-start,
        'versions':{p:importlib.metadata.version(p) for p in ['pyomo','highspy']}}
    write_json(out/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)
    if summary['reference_matches']!=len(rows):raise SystemExit(1)


if __name__=='__main__':main()
