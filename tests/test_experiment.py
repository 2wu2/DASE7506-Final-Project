import copy
import json
import random
from experiment.data import generate,make_case,reference_update
from experiment.io import read_jsonl
from experiment.planning import PatchError,compile_patch,check_plan,solve
from experiment.evaluation import score,deployable_feedback
from experiment.prompts import messages
import pytest


@pytest.mark.parametrize("kind",["capacity","delay","combined","ambiguous","irrelevant"])
def test_oracle_and_compiler_agree(kind):
    case=make_case(random.Random(1),"train-0",kind)
    original=copy.deepcopy(case["initial"])
    actual=compile_patch(original,case["reference"])
    assert actual==reference_update(case)
    assert original==case["initial"]
    result=score(case,json.dumps(case["reference"]))
    assert result["correct"]
    if kind in {"capacity","delay","combined"}:
        assert result["reference_plan_feasible"]
        assert abs(result["relative_cost_gap"])<1e-7


def test_expensive_emergency_required_when_no_supply():
    case=make_case(random.Random(2),"train-1","capacity")
    m=copy.deepcopy(case["initial"])
    T=m["weeks"]
    m["capacity"]={s:[0]*T for s in m["capacity"]}
    m["initial_inventory"]=0;m["shipments"]=[];m["demand"]=[1]*T
    m["backlog_cost"]=1000
    result=solve(m)
    assert result["success"]
    assert result["plan"]["emergency"]==pytest.approx([1]*T)
    assert result["objective"]==pytest.approx(T*m["emergency_cost"])
    assert check_plan(m,result["plan"])["feasible"]


def test_delay_removes_old_arrival_and_preserves_total():
    case=make_case(random.Random(3),"train-2","delay")
    m=compile_patch(case["initial"],case["reference"])
    sid=case["reference"]["shipment_updates"][0]["shipment_id"]
    old=next(x for x in case["initial"]["shipments"] if x["id"]==sid)
    new=next(x for x in m["shipments"] if x["id"]==sid)
    assert new["arrival_week"]==old["arrival_week"]+1
    assert new["quantity"]==old["quantity"]
    assert len(m["shipments"])==len(case["initial"]["shipments"])


def test_schema_acceptance_is_not_semantic_correctness():
    case=make_case(random.Random(4),"test-3","capacity")
    patch=copy.deepcopy(case["reference"])
    patch["capacity_updates"][0]["capacity"]+=1
    raw=json.dumps(patch)
    assert deployable_feedback(case["initial"],raw) is None
    assert not score(case,raw)["correct"]


def test_no_label_leakage_in_prompt_or_feedback():
    case=make_case(random.Random(5),"test-4","capacity")
    a=messages(case)
    changed=copy.deepcopy(case)
    changed["reference"]={"secret":"LABEL_LEAK"}
    changed["event_facts"]={"secret":"FACT_LEAK"}
    assert messages(changed)==a
    assert "LABEL_LEAK" not in json.dumps(a)
    assert deployable_feedback(case["initial"],"{}")==deployable_feedback(changed["initial"],"{}")
    assert messages(case,prompt_version="v2")==messages(changed,prompt_version="v2")


def test_duplicate_update_rejected():
    case=make_case(random.Random(6),"test-5","capacity")
    patch=copy.deepcopy(case["reference"])
    patch["capacity_updates"].append(patch["capacity_updates"][0])
    with pytest.raises(PatchError):compile_patch(case["initial"],patch)


def test_dataset_splits_are_disjoint_and_repeatable(tmp_path):
    first=generate(tmp_path/"one")
    second=generate(tmp_path/"two")
    assert first==second
    seen=set()
    for split in first["files"]:
        rows=read_jsonl(tmp_path/"one"/f"{split}.jsonl")
        ids={r["family_id"] for r in rows}
        assert not (seen & ids)
        seen |= ids


def test_wrong_arrival_plan_detected_by_replay():
    case=make_case(random.Random(7),"test-6","delay")
    result=solve(case["initial"])
    target=reference_update(case)
    # Original plan balances against the wrong confirmed-arrival trajectory.
    assert not check_plan(target,result["plan"])["feasible"]
