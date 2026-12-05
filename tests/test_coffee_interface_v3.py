import json
import pytest
from experiment.coffee_interface_v3 import execute_request
from experiment.coffee_interface_v2 import execute_request as execute_v2
from experiment.coffee_interface import execute_request as reference_execute


@pytest.mark.parametrize('iterator',['shipping_cost_from_roastery_to_cafe','shipping_cost_from_roastery_to_cafe.keys()'])
def test_finite_dictionary_sum_filter_matches_independent_patch(iterator):
    pytest.importorskip('pyomo');pytest.importorskip('highspy')
    code=f"model.user_only = Constraint(expr=sum(model.y_light[j] + model.y_dark[j] for j in {iterator} if j[0] == 'roastery2' and j[1] != 'cafe1') == 0)"
    expected=reference_execute({'method':'structured','raw':json.dumps({'operations':[{'op':'roastery_only_serves','roastery':'roastery2','cafe':'cafe1'}]})})
    result=execute_request({'method':'ported_optiguide_restricted','raw':code})
    assert result['executable']
    assert (result['status'],result['objective'])==(expected['status'],expected['objective'])
    assert not execute_v2({'method':'ported_optiguide_restricted','raw':code})['executable']


@pytest.mark.parametrize('code',['import os','open("x").read()','model.__class__',
    "model.user_c = Constraint(expr=sum(model.x[j] for j in unknown_iterator) == 0)",
    "capacity_in_supplier['supplier1'] /= 2\nm = solver.solve(model)",
    "capacity_in_supplier['supplier1'] /= 2\nprint('done')"])
def test_v3_keeps_execution_boundaries(code):
    assert not execute_request({'method':'ported_optiguide_restricted','raw':code})['executable']
