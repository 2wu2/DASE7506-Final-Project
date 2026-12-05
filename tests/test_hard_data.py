import json
from experiment.hard_data import generate
from experiment.io import read_jsonl
from experiment.evaluation import score


def test_hard_data_references_and_split_separation(tmp_path):
    first = generate(tmp_path)
    train = read_jsonl(tmp_path / 'train.jsonl')
    validation = read_jsonl(tmp_path / 'validation.jsonl')
    assert len(train) == 240 and len(validation) == 60
    assert {x['family_id'] for x in train}.isdisjoint(x['family_id'] for x in validation)
    assert all(x['family_id'].startswith('train-') for x in train)
    for case in train + validation:
        result = score(case, json.dumps(case['reference']))
        assert result['correct']
        if case['kind'] in {'capacity', 'delay', 'combined'}:
            assert result['reference_plan_feasible']
    assert generate(tmp_path) == first
