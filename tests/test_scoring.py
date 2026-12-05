import copy
import json
import random
from experiment.data import make_case,reference_update
from experiment.evaluation import score
from experiment.planning import check_plan,solve
from experiment.report import interval


def test_restrictive_wrong_capacity_can_be_feasible_but_is_not_correct():
    case=make_case(random.Random(8),"test-7","capacity")
    patch=copy.deepcopy(case["reference"])
    for x in patch["capacity_updates"]:x["capacity"]=0
    row=score(case,json.dumps(patch))
    assert not row["correct"]
    assert row["reference_plan_feasible"]
    assert row["relative_cost_gap"]>=-1e-7


def test_refusing_an_apply_case_is_not_excluded_from_plan_denominator():
    case=make_case(random.Random(9),"test-8","capacity")
    raw=json.dumps({"status":"clarify","capacity_updates":[],"shipment_updates":[]})
    row=score(case,raw)
    assert row["reference_plan_feasible"] is False
    assert row["relative_cost_gap"] is None


def test_bootstrap_is_reproducible_and_has_expected_extremes():
    assert interval([1,1,1])==[1,1]
    assert interval([0,0])==[0,0]
    assert interval([0,1,1,0])==interval([0,1,1,0])
