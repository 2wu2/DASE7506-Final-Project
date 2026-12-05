"""Evaluation-only coffee interfaces, using the same official Pyomo model.

Python snippets are restricted to a bounded expression subset. This is an
execution restriction added to the ported baseline, not original OptiGuide.
"""
import ast
from contextlib import redirect_stdout
import io
import json
import math
import re
from .coffee_reference import BASE,DATA_MARKER,CONSTRAINT_MARKER,solve_reference
from .evaluation import parse_output

SCHEMA={
    'scale_demand':{'op','cafe','coffee','factor'},
    'scale_supply':{'op','supplier','factor'},
    'set_shipping_cost':{'op','supplier','roastery','value'},
    'ban_supply_lane':{'op','supplier','roastery'},
    'exclusive_pair':{'op','roastery','cafe'},
    'roastery_only_serves':{'op','roastery','cafe'}}
DATA_NAMES={'capacity_in_supplier','shipping_cost_from_supplier_to_roastery',
    'roasting_cost_light','roasting_cost_dark','shipping_cost_from_roastery_to_cafe',
    'light_coffee_needed_for_cafe','dark_coffee_needed_for_cafe'}


def structured_code(raw):
    patch=parse_output(raw)
    if not isinstance(patch,dict) or set(patch)!={'operations'}:
        raise ValueError('Return exactly {"operations":[one operation]}.')
    operations=patch['operations']
    if not isinstance(operations,list) or len(operations)!=1:
        raise ValueError('Exactly one amendment operation is required.')
    op=operations[0]
    if not isinstance(op,dict) or op.get('op') not in SCHEMA or set(op)!=SCHEMA[op['op']]:
        raise ValueError('Unknown operation or incorrect operation keys.')
    for field,values in [('supplier',{'supplier1','supplier2','supplier3'}),
                          ('roastery',{'roastery1','roastery2'}),
                          ('cafe',{'cafe1','cafe2','cafe3'}),('coffee',{'light','dark','both'})]:
        if field in op and op[field] not in values:raise ValueError(f'Unknown {field}.')
    for field in ['factor','value']:
        if field in op and (type(op[field]) not in {int,float} or not math.isfinite(op[field]) or not 0<=op[field]<=1e6):
            raise ValueError(f'{field} must be a finite nonnegative number <= 1e6.')
    data=[];constraints=[]
    if op['op']=='scale_demand':
        colors=['light','dark'] if op['coffee']=='both' else [op['coffee']]
        for color in colors:
            target=f'{color}_coffee_needed_for_cafe[{op["cafe"]!r}]'
            data.append(f'{target} = {target} * {op["factor"]!r}')
    elif op['op']=='scale_supply':
        target=f'capacity_in_supplier[{op["supplier"]!r}]'
        data.append(f'{target} = {target} * {op["factor"]!r}')
    elif op['op']=='set_shipping_cost':
        data.append(f'shipping_cost_from_supplier_to_roastery[{op["supplier"]!r},{op["roastery"]!r}] = {op["value"]!r}')
    elif op['op']=='ban_supply_lane':
        constraints.append(f'm.addConstr(x[{op["supplier"]!r},{op["roastery"]!r}] == 0, "_")')
    else:
        for cafe in ['cafe1','cafe2','cafe3']:
            if cafe!=op['cafe']:
                for color in ['light','dark']:
                    constraints.append(f'm.addConstr(y_{color}[{op["roastery"]!r},{cafe!r}] == 0, "_")')
        if op['op']=='exclusive_pair':
            for roastery in ['roastery1','roastery2']:
                if roastery!=op['roastery']:
                    for color in ['light','dark']:
                        constraints.append(f'm.addConstr(y_{color}[{roastery!r},{op["cafe"]!r}] == 0, "_")')
    return patch,'\n'.join(data),'\n'.join(constraints)


def expected_operation(question):
    """Private scoring oracle. Never used in prompts, repair or compilation."""
    q=question;kind=q['TYPE']
    if kind in {'demand-increase','demand-increase-light'}:
        op={'op':'scale_demand','cafe':q['VALUE-CAFE'],'coffee':'both' if kind=='demand-increase' else 'light','factor':1+q['VALUE-NUMBER']/100}
    elif kind=='supplier-capacity':op={'op':'scale_supply','supplier':q['VALUE-SUPPLIER'],'factor':0.5}
    elif kind=='supplier-roastery-shipping':op={'op':'set_shipping_cost','supplier':q['VALUE-SUPPLIER'],'roastery':q['VALUE-ROASTERY'],'value':q['VALUE-NUMBER']}
    elif kind=='supply-roastery':op={'op':'ban_supply_lane','supplier':q['VALUE-SUPPLIER'],'roastery':q['VALUE-ROASTERY']}
    elif kind in {'exclusive-roastery-cafe','incompatible-roastery-cafes'}:
        op={'op':'exclusive_pair' if kind=='exclusive-roastery-cafe' else 'roastery_only_serves','roastery':q['VALUE-ROASTERY'],'cafe':q['VALUE-CAFE']}
    else:raise ValueError('Unsupported reference category')
    return {'operations':[op]}


def canonical(patch):
    def visit(value):
        if isinstance(value,float):return round(value,10)
        if isinstance(value,dict):return {k:visit(v) for k,v in value.items()}
        if isinstance(value,list):return [visit(v) for v in value]
        return value
    return visit(patch)


def extract_python(raw):
    match=re.fullmatch(r'\s*```(?:python)?\s*\n?(.*?)```\s*',raw,re.DOTALL)
    return match.group(1).strip() if match else raw.strip()


def checked_generated(code):
    """Conservative allowlist, plus subprocess time limit in the caller.

Not an OS sandbox and not the original OptiGuide executor. It intentionally
rejects imports, IO, introspection, function definitions and unbounded loops.
"""
    tree=ast.parse(code)
    allowed={ast.Module,ast.Assign,ast.Expr,ast.For,ast.If,ast.Compare,ast.BinOp,
        ast.UnaryOp,ast.Subscript,ast.Constant,ast.Name,ast.Load,ast.Store,ast.Tuple,
        ast.List,ast.Attribute,ast.Call,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.USub,
        ast.Eq,ast.NotEq,ast.GtE,ast.LtE,ast.Gt,ast.Lt,ast.GeneratorExp,
        ast.comprehension,ast.keyword}
    nodes=list(ast.walk(tree))
    if len(nodes)>600:raise ValueError('Snippet too complex.')
    for node in nodes:
        if type(node) not in allowed:raise ValueError(f'Unsupported Python syntax: {type(node).__name__}')
        if isinstance(node,ast.Name) and node.id.startswith('_'):raise ValueError('Private names are not allowed.')
        if isinstance(node,ast.Constant) and isinstance(node.value,(int,float)) and (not math.isfinite(node.value) or abs(node.value)>1e6):raise ValueError('Numeric literal out of range.')
        if isinstance(node,ast.Attribute):
            name=ast.unparse(node)
            permitted={'model.x','model.y_light','model.y_dark','model.user_constraints.add'}|{x+'.keys' for x in DATA_NAMES}|{x+'.items' for x in DATA_NAMES}
            if name not in permitted and not (isinstance(node.value,ast.Name) and node.value.id=='model' and node.attr.startswith('user_') and len(node.attr)<64):
                raise ValueError(f'Unsupported attribute: {name}')
        if isinstance(node,ast.Call):
            calls={'Constraint','ConstraintList','sum','model.user_constraints.add'}|{x+'.keys' for x in DATA_NAMES}|{x+'.items' for x in DATA_NAMES}
            if ast.unparse(node.func) not in calls:raise ValueError('Unsupported function call.')
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Subscript) and isinstance(target.value,ast.Name) and target.value.id in DATA_NAMES:continue
                if isinstance(target,ast.Attribute) and isinstance(target.value,ast.Name) and target.value.id=='model' and target.attr.startswith('user_'):continue
                raise ValueError('Only data dictionary assignments or model.user_* constraints are supported.')
        if isinstance(node,(ast.For,ast.comprehension)):
            iterator=node.iter
            if not (isinstance(iterator,ast.Name) and iterator.id in {'suppliers','roasteries','cafes'}):
                raise ValueError('Loops may iterate only over fixed supplier/roastery/cafe lists.')
            targets=[x.id for x in ast.walk(node.target) if isinstance(x,ast.Name)]
            if any(x in DATA_NAMES|{'model','Constraint','ConstraintList','sum','suppliers','roasteries','cafes'} for x in targets):raise ValueError('Protected loop variable.')
    return compile(tree,'<restricted-generated-coffee-patch>','exec')


def solve_python(raw):
    from pyomo.environ import Constraint,ConstraintList,SolverFactory,TerminationCondition
    code=extract_python(raw)
    compiled=checked_generated(code)
    source=(BASE/'benchmark/application/coffee_pyomo.py').read_text()
    before,tail=source.split(DATA_MARKER);middle,_=tail.split(CONSTRAINT_MARKER)
    env={};exec(compile(before,'<official-coffee-data>','exec'),env)
    def execute():
        names=DATA_NAMES|{'model','suppliers','roasteries','cafes'}
        local={k:env[k] for k in names if k in env}
        # Lists can be needed for a data-only loop before model components exist.
        local.setdefault('cafes',['cafe1','cafe2','cafe3'])
        local.setdefault('roasteries',['roastery1','roastery2'])
        local.setdefault('suppliers',['supplier1','supplier2','supplier3'])
        for name in ['x','y_light','y_dark']:
            if hasattr(env['model'],name):local[name]=getattr(env['model'],name)
        local.update(Constraint=Constraint,ConstraintList=ConstraintList,__builtins__={'sum':sum})
        exec(compiled,local,local)
    is_constraint='Constraint' in code
    if not is_constraint:execute()
    exec(compile(middle,'<official-coffee-model>','exec'),env)
    if is_constraint:execute()
    solver=SolverFactory('highs');solver.options['threads']=1;solver.options['time_limit']=30
    result=solver.solve(env['model'],load_solutions=False)
    status=result.solver.termination_condition
    if status==TerminationCondition.optimal:
        env['model'].solutions.load_from(result)
        return {'status':'optimal','objective':float(env['model'].obj())}
    return {'status':str(status),'objective':None}


def execute_request(request):
    if request['method']=='structured':
        patch,data,constraints=structured_code(request['raw'])
        return {**solve_reference(data,constraints),'patch':patch}
    if request['method']=='ported_optiguide_restricted':return solve_python(request['raw'])
    raise ValueError('Unknown method')


def main():
    import sys
    request=json.loads(sys.stdin.read())
    try:
        with redirect_stdout(io.StringIO()):result=execute_request(request)
        result['executable']=True
    except Exception as exc:result={'executable':False,'error':f'{type(exc).__name__}: {exc}'}
    print(json.dumps(result))


if __name__=='__main__':main()
