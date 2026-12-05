"""Post-hoc interface correction, separate from the frozen v1 implementation.

Only normalize unambiguous containers, Markdown and data-dictionary augmented
assignments. Do not repair invalid JSON/Python, remove solve/print statements,
change values, invent entities, or relax the original execution allowlist.
"""
import ast
from contextlib import redirect_stdout
import copy
import io
import json
import re
from . import coffee_interface as v1
from .evaluation import parse_output


def normalize_structured(raw):
    payload=parse_output(raw)
    actions=[]
    if isinstance(payload,dict) and 'op' in payload:
        payload={'operations':[payload]};actions.append('wrapped_bare_operation')
    elif isinstance(payload,list) and len(payload)==1:
        payload={'operations':payload};actions.append('wrapped_singleton_list')
    elif isinstance(payload,dict) and set(payload)=={'operations'} and isinstance(payload['operations'],dict):
        payload={'operations':[payload['operations']]};actions.append('wrapped_singleton_operations_object')
    # The frozen validator checks all keys/entities/values after normalization.
    patch,data,constraints=v1.structured_code(json.dumps(payload))
    return patch,data,constraints,actions


def normalize_python(raw):
    actions=[]
    if '```' in raw:
        matches=list(re.finditer(r'```(?:python|py)?[ \t]*\r?\n(.*?)```',raw,re.DOTALL|re.IGNORECASE))
        if len(matches)!=1 or raw.count('```')!=2:
            raise ValueError('Require exactly one complete Python Markdown block.')
        match=matches[0]
        code=match.group(1)
        if (raw[:match.start()]+raw[match.end():]).strip():actions.append('extracted_single_python_block_from_prose')
    else:code=raw
    tree=ast.parse(code)
    class ExpandAugAssign(ast.NodeTransformer):
        def visit_AugAssign(self,node):
            target=node.target
            if not (isinstance(target,ast.Subscript) and isinstance(target.value,ast.Name)
                    and target.value.id in v1.DATA_NAMES and isinstance(node.op,(ast.Add,ast.Sub,ast.Mult,ast.Div))):
                raise ValueError('Augmented assignment is supported only on known data dictionary entries.')
            def simple_key(value):
                return isinstance(value,(ast.Name,ast.Constant)) or (isinstance(value,ast.Tuple) and all(simple_key(x) for x in value.elts))
            if not simple_key(target.slice):raise ValueError('Data key must be a literal or fixed loop variable.')
            loaded=copy.deepcopy(target)
            for child in ast.walk(loaded):
                if hasattr(child,'ctx'):child.ctx=ast.Load()
            actions.append('expanded_data_augassign_'+type(node.op).__name__)
            return ast.copy_location(ast.Assign(targets=[target],value=ast.BinOp(left=loaded,op=node.op,right=node.value)),node)
    normalized=ast.fix_missing_locations(ExpandAugAssign().visit(tree))
    code=ast.unparse(normalized)
    v1.checked_generated(code)
    return code,actions


def execute_request(request):
    stage='normalization';actions=[]
    try:
        with redirect_stdout(io.StringIO()):
            if request['method']=='structured':
                patch,data,constraints,actions=normalize_structured(request['raw'])
                stage='solver_execution'
                result={**v1.solve_reference(data,constraints),'patch':patch}
            elif request['method']=='ported_optiguide_restricted':
                code,actions=normalize_python(request['raw'])
                stage='solver_execution'
                result=v1.solve_python(code)
            else:raise ValueError('Unknown interface method.')
        return {**result,'executable':True,'normalizations':actions,'executor_version':'v2_lossless_normalization'}
    except Exception as exc:
        return {'executable':False,'error':f'{type(exc).__name__}: {exc}',
            'error_class':type(exc).__name__,'error_stage':stage,
            'normalizations':actions,'executor_version':'v2_lossless_normalization'}


def main():
    import sys
    print(json.dumps(execute_request(json.loads(sys.stdin.read()))))


if __name__=='__main__':main()
