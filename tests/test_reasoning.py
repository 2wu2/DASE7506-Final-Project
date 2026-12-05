import copy
import json
from experiment.reasoning import feedback, conversation, evaluate


def case():
    from experiment.data import make_case
    import random
    c=make_case(random.Random(123),'unit','capacity')
    c['initial']['capacity']['A'][1]=12
    c['notice']='Supplier A retains 75% in week 2.'
    c['reference']={'status':'apply','capacity_updates':[{'supplier':'A','week':2,'capacity':9}],'shipment_updates':[]}
    c['event_facts']={'kind':'capacity','capacity_values':copy.deepcopy(c['reference']['capacity_updates']),'shipment_values':[]}
    return c


def response(c):
    return {'patch':c['reference'],'checks':[{'target':'capacity','supplier':'A','week':2,'old':12,'numerator':3,'denominator':4,'new':9,'evidence':'retains 75%'}]}


def test_valid_record_and_reference_plan():
    c=case();raw=json.dumps(response(c));assert feedback(c,raw,'records') is None
    assert evaluate(c,raw,'records')['correct']
    assert evaluate(c,raw,'records')['reference_plan_feasible']


def test_no_reference_leak_in_prompt_or_feedback():
    c=case();raw=json.dumps(response(c));before=conversation(c,'records');f=feedback(c,raw,'records')
    c['reference']={'private':'SECRET_ORACLE'};c['event_facts']={'secret':'SECRET_FACT'}
    assert conversation(c,'records')==before
    assert feedback(c,raw,'records')==f
    assert 'SECRET' not in json.dumps(before)


def test_reject_bad_arithmetic():
    c=case();r=response(c);r['checks'][0]['new']=8
    assert 'Arithmetic' in feedback(c,json.dumps(r),'records')


def test_reject_wrong_old_and_evidence():
    c=case();r=response(c);r['checks'][0]['old']=16
    assert 'Old value' in feedback(c,json.dumps(r),'records')
    r=response(c);r['checks'][0]['evidence']='not in notice'
    assert 'Evidence' in feedback(c,json.dumps(r),'records')


def test_reject_missing_duplicate_and_zero_denominator():
    c=case();r=response(c);r['checks']=[]
    assert feedback(c,json.dumps(r),'records')
    r=response(c);r['checks']*=2
    assert 'Duplicate' in feedback(c,json.dumps(r),'records')
    r=response(c);r['checks'][0]['denominator']=0
    assert feedback(c,json.dumps(r),'records')


def test_semantically_wrong_but_consistent_is_not_oracle_repaired():
    c=case();r=response(c);r['checks'][0].update(numerator=1,denominator=2,new=6)
    r['patch']['capacity_updates'][0]['capacity']=6
    assert feedback(c,json.dumps(r),'records') is None
    # The checker does NOT infer percentages from text; this limitation is explicit.


def test_direct_feedback_does_not_gain_record_oracle():
    c=case();assert feedback(c,json.dumps(c['reference']),'direct') is None
    assert feedback(c,'not JSON','direct')
