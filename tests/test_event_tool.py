import copy
import json
import pytest
from experiment.event_tool import compile_events,conversation,feedback
from experiment.data import make_case
from experiment.planning import PatchError
from experiment.orqa import parse_answer,conversation as orqa_conversation
import random


def sample():
    c=make_case(random.Random(3),'tool-test','capacity')
    c['initial']['capacity']['A'][1:4]=[8,12,16]
    return c


def events():return {'status':'apply','capacity_events':[{'supplier':'A','start_week':2,'end_week':4,'mode':'reduce_percent','value':25}],'shipment_events':[]}


def test_reads_each_week_and_preserves_input():
    c=sample();before=copy.deepcopy(c['initial']);patch,trace=compile_events(c['initial'],events())
    assert [x['capacity'] for x in patch['capacity_updates']]==[6,9,12]
    assert [x['old'] for x in trace]==[8,12,16]
    assert c['initial']==before


def test_modes_are_distinct():
    c=sample();e=events();e['capacity_events'][0]['mode']='retain_percent'
    assert [x['capacity'] for x in compile_events(c['initial'],e)[0]['capacity_updates']]==[2,3,4]
    e['capacity_events'][0].update(mode='set',value=5)
    assert [x['capacity'] for x in compile_events(c['initial'],e)[0]['capacity_updates']]==[5,5,5]


@pytest.mark.parametrize('field,value',[('value',True),('value',101),('start_week',0),('end_week',7),('supplier','Z'),('mode','eval')])
def test_invalid_intent_rejected(field,value):
    e=events();e['capacity_events'][0][field]=value
    with pytest.raises(PatchError):compile_events(sample()['initial'],e)


def test_no_implicit_rounding_or_overlaps():
    c=sample();c['initial']['capacity']['A'][1]=7
    with pytest.raises(PatchError):compile_events(c['initial'],events())
    e=events();e['capacity_events']*=2
    with pytest.raises(PatchError):compile_events(sample()['initial'],e)


def test_shipment_delay_replaces_arrival_and_cannot_overrun():
    c=sample();e={'status':'apply','capacity_events':[],'shipment_events':[{'shipment_id':'S1','mode':'delay_weeks','value':2}]}
    p,t=compile_events(c['initial'],e)
    assert p['shipment_updates']==[{'shipment_id':'S1','arrival_week':4}]
    e['shipment_events'][0]['value']=8
    with pytest.raises(PatchError):compile_events(c['initial'],e)


def test_no_labels_in_event_prompt_or_tool():
    c=sample();e=events();before=conversation(c,'calculator');answer=feedback(c,json.dumps(e),'calculator')
    c['reference']={'secret':'PRIVATE_LABEL'};c['event_facts']={'secret':'PRIVATE_FACT'}
    assert conversation(c,'calculator')==before
    assert feedback(c,json.dumps(e),'calculator')==answer


def test_orqa_zero_based_mapping_and_no_leak():
    assert parse_answer('C')==2
    assert parse_answer('Answer: (D).')==3
    assert parse_answer('A or C') is None
    r={'CONTEXT':'Context','QUESTION':'Question','OPTIONS':['x','y','z','w'],'TARGET_ANSWER':2,'REASONING':'PRIVATE_REASONING'}
    before=orqa_conversation(r);r.update(TARGET_ANSWER=0,REASONING='OTHER_SECRET')
    assert orqa_conversation(r)==before
    assert 'PRIVATE_REASONING' not in json.dumps(before)


def test_orqa_validation_prefix_parser_does_not_search_rationale():
    from experiment.orqa_v2 import parse_answer as calibrated
    assert calibrated('B. Assignment problem')==1
    assert calibrated('C. Tasks, Workstation')==2
    assert calibrated('I think B is correct') is None
    assert calibrated('A or C') is None
