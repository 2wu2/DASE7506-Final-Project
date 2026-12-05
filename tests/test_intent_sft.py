import json
from pathlib import Path
from experiment.intent_sft_data import pair,prepare,STRATA
from experiment.event_tool import compile_events,conversation
from experiment.evaluation import normalized
import random


def test_verified_event_labels_and_hidden_fields():
    for layer in STRATA:
        for style in ['train','dev','test']:
            rows=pair(random.Random(123),'train-unit-'+layer,layer,style)
            assert rows[0]['initial']==rows[1]['initial']
            assert rows[0]['reference']!=rows[1]['reference']
            for c in rows:
                patch,_=compile_events(c['initial'],c['training_target'])
                assert normalized(patch)==normalized(c['reference'])
                before=conversation(c,'calculator')
                c['training_target']={'secret':'PRIVATE'};c['reference']={'secret':'PRIVATE'};c['event_facts']={'secret':'PRIVATE'}
                assert conversation(c,'calculator')==before
                assert 'PRIVATE' not in json.dumps(before)


