import json
import random
from experiment.recovery_stress import generate_pair,decision_metrics,reference_model,STRATA
from experiment.evaluation import score
from experiment.data import reference_update
from experiment.planning import compile_patch


def test_all_reference_cases_and_independent_models():
    for layer in STRATA:
        pair=generate_pair(random.Random(12),'unit-'+layer,layer)
        assert pair[0]['family_id']==pair[1]['family_id']
        assert pair[0]['initial']==pair[1]['initial']
        assert pair[0]['reference']!=pair[1]['reference']
        for c in pair:
            assert score(c,json.dumps(c['reference']))['correct']
            assert compile_patch(c['initial'],c['reference'])==reference_update(c)
            assert compile_patch(c['initial'],c['reference'])==reference_model(c)
            m=decision_metrics(c,c['reference'])
            assert m['reference_feasible'] and m['protected_components_preserved']
            assert abs(m['relative_cost_gap'])<1e-8


def test_no_change_is_still_evaluated_for_decision_feasibility():
    c=generate_pair(random.Random(4),'withdrawal','withdrawal')[1]
    assert c['reference']['status']=='no_change'
    assert decision_metrics(c,c['reference'])['reference_feasible']
    assert not decision_metrics(c,None)['plan_generated']


def test_detects_unrelated_component_changes():
    c=generate_pair(random.Random(5),'scope','delay_replacement')[0]
    p={'status':'apply','capacity_updates':[{'supplier':'A','week':1,'capacity':0}],
       'shipment_updates':c['reference']['shipment_updates']}
    assert not decision_metrics(c,p)['protected_components_preserved']
