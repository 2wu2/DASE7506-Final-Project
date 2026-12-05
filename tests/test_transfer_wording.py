import copy
import json
import random
from experiment.intent_sft_data import pair,STRATA
from experiment.transfer_wording import rewritten
from experiment.event_tool import conversation,compile_events
from experiment.evaluation import normalized


def test_rewrites_leave_verified_model_inputs_and_targets_unchanged():
    for layer in STRATA:
        for c in pair(random.Random(15),'transfer-unit-'+layer,layer,'test'):
            original=copy.deepcopy(c)
            for form in range(3):
                notice=rewritten(c,form)
                assert notice and notice!=c['notice']
                assert c==original
                r={**c,'notice':notice}
                patch,_=compile_events(r['initial'],r['training_target'])
                assert normalized(patch)==normalized(c['reference'])


def test_rewrite_labels_do_not_enter_deployment_prompt():
    c=pair(random.Random(16),'transfer-unit','percentage','test')[0]
    c['notice']=rewritten(c,0);before=conversation(c,'calculator')
    c['reference']={'PRIVATE':'answer'};c['training_target']={'PRIVATE':'label'};c['source_case_id']='PRIVATE_SOURCE'
    assert conversation(c,'calculator')==before
    assert 'PRIVATE' not in json.dumps(before)
