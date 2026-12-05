import json
import pytest
from experiment.coffee_interface_v2 import normalize_structured,normalize_python,execute_request
from experiment.coffee_interface import solve_python,execute_request as execute_v1


@pytest.mark.parametrize('container',['bare','list','object','canonical'])
def test_equivalent_json_containers(container):
    op={'op':'scale_supply','supplier':'supplier2','factor':0.5}
    value={'bare':op,'list':[op],'object':{'operations':op},'canonical':{'operations':[op]}}[container]
    patch,_,_,_=normalize_structured(json.dumps(value))
    assert patch=={'operations':[op]}


def test_invalid_json_or_extra_keys_are_not_repaired():
    for raw in ['{"operations":[]}}', '{"operations":[],"answer":123}',
                '{"op":"scale_supply","supplier":"supplier4","factor":0.5}',
                '{"op":"scale_supply","supplier":"supplier1","factor":true}']:
        assert not execute_request({'method':'structured','raw':raw})['executable']


@pytest.mark.parametrize('operator,number',[('+=',5),('-=',10),('*=',0.5),('/=',2)])
def test_augmented_assignments_preserve_solver_result(operator,number):
    pytest.importorskip('pyomo');pytest.importorskip('highspy')
    aug=f"capacity_in_supplier['supplier1'] {operator} {number}"
    ordinary=f"capacity_in_supplier['supplier1'] = capacity_in_supplier['supplier1'] {operator[0]} {number}"
    result=execute_request({'method':'ported_optiguide_restricted','raw':aug})
    assert result['executable']
    assert {k:result[k] for k in ['status','objective']}==solve_python(ordinary)


def test_one_fenced_block_with_prose_is_a_format_wrapper():
    code,actions=normalize_python("Amendment:\n```python\ncapacity_in_supplier['supplier1'] /= 2\n```\nThis halves the recorded cap.")
    assert 'extracted_single_python_block_from_prose' in actions
    assert 'expanded_data_augassign_Div' in actions
    assert '/ 2' in code


@pytest.mark.parametrize('raw',[
    'import os', 'open("secret.txt").read()', 'model.__class__',
    "capacity_in_supplier['supplier1'] /= 2\nm = solver.solve(model)",
    "capacity_in_supplier['supplier1'] /= 2\nprint('done')",
    "capacity_in_supplier[sum([1])] /= 2",
    "model.x['supplier1','roastery1'] += 1",
    "```python\ncapacity_in_supplier['supplier1'] /= 2\n```\n```python\ncapacity_in_supplier['supplier2'] /= 2\n```",
    '```python\ncapacity_in_supplier[',
])
def test_correction_does_not_relax_execution_restrictions(raw):
    result=execute_request({'method':'ported_optiguide_restricted','raw':raw})
    assert not result['executable']
