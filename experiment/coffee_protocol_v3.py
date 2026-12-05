"""Explicit protocol v3; bounded dictionary support and bare single JSON. Not native OptiGuide."""
from .coffee_run import official_prompts,MEANING
from .coffee_reference import BASE

STRUCTURED_SYSTEM='''Return exactly one JSON operation object. For example:
{"op":"scale_supply","supplier":"supplier2","factor":0.75}
This is a format-only example; calculate actual values from the question.
Choose one operation with exactly these fields:
scale_demand: op, cafe, coffee, factor. coffee is light, dark or both. Multiply recorded demand by factor; increasing BY p percent means 1+p/100.
scale_supply: op, supplier, factor. Multiply recorded supply capacity.
set_shipping_cost: op, supplier, roastery, value. Replace that lane's cost.
ban_supply_lane: op, supplier, roastery. Forbid that lane's flow.
exclusive_pair: op, roastery, cafe. Cafe buys only from the roastery AND roastery serves only the cafe.
roastery_only_serves: op, roastery, cafe. Roastery serves only the cafe, while that cafe may still buy elsewhere.
Use actual entity names, finite nonnegative numbers, and no unrelated fields. Return the bare operation object, without an operations wrapper or prose.
'''
PYTHON_CONTRACT='''FINAL OUTPUT CONTRACT: output only the small amendment snippet in one Python code block. The host constructs and solves the model; you must NOT write solve calls, print calls, imports, functions or model creation.
For numeric data changes use the existing global dictionaries, before model construction. Data-entry +=, -=, *= and /= are accepted.
For added constraints use model.user_<name> = Constraint(expr=...) or model.user_constraints = ConstraintList() and model.user_constraints.add(...), after model construction.
Iterate only over fixed lists suppliers, roasteries, cafes or existing public model dictionaries (including keys/items). Boolean and/or filters over their keys are supported. Constraint, ConstraintList, sum and the existing data dictionaries' keys/items are supported. The host's execution restrictions reject other calls.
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


def system_prompt(method):
    prompts=official_prompts()
    source=(BASE/'benchmark/application/coffee_pyomo.py').read_text().split('\nsolver = SolverFactory')[0]+'\n# OPTIGUIDE CONSTRAINT CODE GOES HERE\n'
    if method=='structured':
        system=STRUCTURED_SYSTEM+MEANING+'\nMODEL SOURCE:\n'+source+'\nOriginal optimal objective: 2470.'
    else:
        system=prompts['WRITER_SYSTEM_MSG'].format(solver_software='pyomo',source_code=source,doc_str='',example_qa='',execution_result='Original optimal objective: 2470.')+'\n'+MEANING+'\n'+PYTHON_CONTRACT
    return system,source,prompts
