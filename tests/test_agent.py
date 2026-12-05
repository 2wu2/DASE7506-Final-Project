from experiment.agent import run
from experiment.io import read_jsonl

def test_reference_free_and_clarification():
 c=read_jsonl('data/transfer_wording_v1/canonical.jsonl')[0]
 r=run(c['initial'],c['notice'],['{"status":"clarify","capacity_events":[],"shipment_events":[]}'])
 assert r['state']=='ask_user'
 assert not any(x['action']=='solve_recovery' for x in r['trace'])

def test_invalid_then_repair():
 c=read_jsonl('data/transfer_wording_v1/canonical.jsonl')[0]
 r=run(c['initial'],c['notice'],['invalid','{"status":"no_change","capacity_events":[],"shipment_events":[]}'])
 assert r['state']=='propose_plan'
 assert [x['action'] for x in r['trace']]==['extract_events','compile_events','repair_events','compile_events','solve_recovery','verify_plan']

def test_bounded_failure():
 c=read_jsonl('data/transfer_wording_v1/canonical.jsonl')[0]
 assert run(c['initial'],c['notice'],['bad','bad','bad'])['state']=='abstain'
