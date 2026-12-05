import ast
import json
from pathlib import Path
import pytest
from experiment.coffee_interface import checked_generated,structured_code,expected_operation,execute_request
from experiment.coffee_reference import BASE


@pytest.mark.parametrize('snippet',[
    'import os', 'open("secret.txt").read()',
    'model.__class__', 'while True: pass',
    'for model in cafes: pass', 'capacity_in_supplier = {}',
    'model.x = 0', 'model.user_x = sum([1]*99999999)',
])
def test_generated_code_restrictions(snippet):
    with pytest.raises(ValueError):checked_generated(snippet)


def test_structured_rejects_unknown_targets_and_boolean_numbers():
    for op in [dict(op='scale_supply',supplier='unknown',factor=.5),
               dict(op='scale_supply',supplier='supplier1',factor=True)]:
        with pytest.raises(ValueError):structured_code(json.dumps({'operations':[op]}))


def test_coffee_interfaces_match_official_reference_all_cases():
    pytest.importorskip('pyomo')
    pytest.importorskip('highspy')
    qs=json.loads((BASE/'benchmark/QAs/coffee.benchmark.json').read_text())['questions']
    class Translate(ast.NodeTransformer):
        def visit_Call(self,node):
            if ast.unparse(node.func)=='m.addConstr':
                return ast.Call(func=ast.parse('model.user_constraints.add',mode='eval').body,
                                args=node.args[:1],keywords=[])
            return self.generic_visit(node)
    for q in qs:
        structured=execute_request({'method':'structured','raw':json.dumps(expected_operation(q))})
        data=q.get('DATA CODE','')
        constraints=q.get('CONSTRAINT CODE','')
        if constraints:
            translated=ast.unparse(Translate().visit(ast.parse(constraints)))
            code='model.user_constraints = ConstraintList()\n'+translated
        else:code=data
        python=execute_request({'method':'ported_optiguide_restricted','raw':code})
        assert python=={k:v for k,v in structured.items() if k!='patch'}
        expected=q['GT EXEC RESULT']
        if isinstance(expected,(int,float)):
            assert structured['objective']==pytest.approx(expected,rel=1e-6,abs=1e-6)
        else:assert structured['status']=='infeasible'
