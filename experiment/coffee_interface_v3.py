"""Compatibility extension: fixed public dictionaries and boolean filters.

Separate from frozen v1/v2. No imports/IO/private attributes, no solve/print,
and no correction of numeric values or invalid syntax are added.
"""
import ast
import copy
from contextlib import redirect_stdout
import io
import json
import re
from . import coffee_interface as v1
from . import coffee_interface_v2 as v2


def checked_generated(code):
    tree=ast.parse(code)
    allowed={ast.Module,ast.Assign,ast.Expr,ast.For,ast.If,ast.Compare,ast.BinOp,
        ast.UnaryOp,ast.Subscript,ast.Constant,ast.Name,ast.Load,ast.Store,ast.Tuple,
        ast.List,ast.Attribute,ast.Call,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.USub,
        ast.Eq,ast.NotEq,ast.GtE,ast.LtE,ast.Gt,ast.Lt,ast.GeneratorExp,
        ast.comprehension,ast.keyword,ast.BoolOp,ast.And,ast.Or}
    nodes=list(ast.walk(tree))
    if len(nodes)>600:raise ValueError('Snippet too complex.')
    fixed={'suppliers','roasteries','cafes'}|v1.DATA_NAMES
    for node in nodes:
        if type(node) not in allowed:raise ValueError(f'Unsupported Python syntax: {type(node).__name__}')
        if isinstance(node,ast.Name) and node.id.startswith('_'):raise ValueError('Private names are not allowed.')
        if isinstance(node,ast.Constant) and isinstance(node.value,(int,float)):
            import math
            if not math.isfinite(node.value) or abs(node.value)>1e6:raise ValueError('Numeric literal out of range.')
        if isinstance(node,ast.Attribute):
            name=ast.unparse(node)
            permitted={'model.x','model.y_light','model.y_dark','model.user_constraints.add'}|{x+'.keys' for x in v1.DATA_NAMES}|{x+'.items' for x in v1.DATA_NAMES}
            if name not in permitted and not (isinstance(node.value,ast.Name) and node.value.id=='model' and node.attr.startswith('user_') and len(node.attr)<64):raise ValueError('Unsupported attribute: '+name)
        if isinstance(node,ast.Call):
            calls={'Constraint','ConstraintList','sum','model.user_constraints.add'}|{x+'.keys' for x in v1.DATA_NAMES}|{x+'.items' for x in v1.DATA_NAMES}
            if ast.unparse(node.func) not in calls:raise ValueError('Unsupported function call.')
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Subscript) and isinstance(target.value,ast.Name) and target.value.id in v1.DATA_NAMES:continue
                if isinstance(target,ast.Attribute) and isinstance(target.value,ast.Name) and target.value.id=='model' and target.attr.startswith('user_'):continue
                raise ValueError('Only data dictionary assignments or model.user_* constraints are supported.')
        if isinstance(node,(ast.For,ast.comprehension)):
            iterator=node.iter
            direct=isinstance(iterator,ast.Name) and iterator.id in fixed
            dictionary_method=isinstance(iterator,ast.Call) and not iterator.args and not iterator.keywords and isinstance(iterator.func,ast.Attribute) and isinstance(iterator.func.value,ast.Name) and iterator.func.value.id in v1.DATA_NAMES and iterator.func.attr in {'keys','items'}
            if not (direct or dictionary_method):raise ValueError('Loops may iterate only over fixed model entity lists or public model dictionaries.')
            targets=[x.id for x in ast.walk(node.target) if isinstance(x,ast.Name)]
            if any(x in fixed|{'model','Constraint','ConstraintList','sum'} for x in targets):raise ValueError('Protected loop variable.')
    return compile(tree,'<restricted-generated-coffee-patch-v3>','exec')


def normalize_python(raw):
    actions=[]
    if '```' in raw:
        matches=list(re.finditer(r'```(?:python|py)?[ \t]*\r?\n(.*?)```',raw,re.DOTALL|re.IGNORECASE))
        if len(matches)!=1 or raw.count('```')!=2:raise ValueError('Require exactly one complete Python Markdown block.')
        match=matches[0];code=match.group(1)
        if (raw[:match.start()]+raw[match.end():]).strip():actions.append('extracted_single_python_block_from_prose')
    else:code=raw
    class Expand(ast.NodeTransformer):
        def visit_AugAssign(self,node):
            t=node.target
            if not (isinstance(t,ast.Subscript) and isinstance(t.value,ast.Name) and t.value.id in v1.DATA_NAMES and isinstance(node.op,(ast.Add,ast.Sub,ast.Mult,ast.Div))):raise ValueError('Augmented assignment only supported on known data entries.')
            def simple(x):return isinstance(x,(ast.Name,ast.Constant)) or (isinstance(x,ast.Tuple) and all(simple(y) for y in x.elts))
            if not simple(t.slice):raise ValueError('Data key must be literal or fixed loop variable.')
            loaded=copy.deepcopy(t)
            for x in ast.walk(loaded):
                if hasattr(x,'ctx'):x.ctx=ast.Load()
            actions.append('expanded_data_augassign_'+type(node.op).__name__)
            return ast.copy_location(ast.Assign(targets=[t],value=ast.BinOp(left=loaded,op=node.op,right=node.value)),node)
    code=ast.unparse(ast.fix_missing_locations(Expand().visit(ast.parse(code))))
    checked_generated(code)
    return code,actions


def solve_python(code):
    from pyomo.environ import Constraint,ConstraintList,SolverFactory,TerminationCondition
    compiled=checked_generated(code)
    source=(v1.BASE/'benchmark/application/coffee_pyomo.py').read_text()
    before,tail=source.split(v1.DATA_MARKER);middle,_=tail.split(v1.CONSTRAINT_MARKER)
    env={};exec(compile(before,'<official-coffee-data>','exec'),env)
    def apply():
        names=v1.DATA_NAMES|{'model','suppliers','roasteries','cafes'}
        local={k:env[k] for k in names if k in env}
        local.setdefault('cafes',['cafe1','cafe2','cafe3']);local.setdefault('roasteries',['roastery1','roastery2']);local.setdefault('suppliers',['supplier1','supplier2','supplier3'])
        for name in ['x','y_light','y_dark']:
            if hasattr(env['model'],name):local[name]=getattr(env['model'],name)
        local.update(Constraint=Constraint,ConstraintList=ConstraintList,__builtins__={'sum':sum})
        exec(compiled,local,local)
    is_constraint='Constraint' in code
    if not is_constraint:apply()
    exec(compile(middle,'<official-coffee-model>','exec'),env)
    if is_constraint:apply()
    solver=SolverFactory('highs');solver.options['threads']=1;solver.options['time_limit']=30
    result=solver.solve(env['model'],load_solutions=False);status=result.solver.termination_condition
    if status==TerminationCondition.optimal:
        env['model'].solutions.load_from(result);return {'status':'optimal','objective':float(env['model'].obj())}
    return {'status':str(status),'objective':None}


def execute_request(request):
    stage='normalization';actions=[]
    try:
        with redirect_stdout(io.StringIO()):
            if request['method']=='structured':
                patch,data,constraints,actions=v2.normalize_structured(request['raw']);stage='solver_execution'
                result={**v1.solve_reference(data,constraints),'patch':patch}
            else:
                if request['method']!='ported_optiguide_restricted':raise ValueError('Unknown interface method.')
                code,actions=normalize_python(request['raw']);stage='solver_execution';result=solve_python(code)
        return {**result,'executable':True,'normalizations':actions,'executor_version':'v3_bounded_dictionary_iteration'}
    except Exception as exc:return {'executable':False,'error':f'{type(exc).__name__}: {exc}','error_stage':stage,'normalizations':actions,'executor_version':'v3_bounded_dictionary_iteration'}


if __name__=='__main__':
    import sys
    print(json.dumps(execute_request(json.loads(sys.stdin.read()))))
