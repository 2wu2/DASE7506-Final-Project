"""Training-only arithmetic coverage plus easy replay; no test data consumed."""
from collections import Counter,defaultdict
import random
from .io import read_jsonl,write_json,write_jsonl,digest


def prepare():
    rng=random.Random(750612)
    hard=read_jsonl('data/hard_v1/train.jsonl')
    easy=read_jsonl('data/train.jsonl')
    grouped=defaultdict(list)
    for row in easy:grouped[row['kind']].append(row)
    replay=[]
    for kind in sorted(grouped):
        rng.shuffle(grouped[kind]);replay.extend(grouped[kind][:30])
    rows=[{**x,'training_target':x['reference']} for x in hard+replay]
    rng.shuffle(rows)
    assert len(rows)==360 and len({x['family_id'] for x in rows})==360
    assert all(x['family_id'].startswith('train-') for x in rows)
    development=read_jsonl('data/hard_v1/validation.jsonl')+read_jsonl('data/validation.jsonl')+read_jsonl('data/development_challenge.jsonl')
    assert {x['family_id'] for x in rows}.isdisjoint(x['family_id'] for x in development)
    manifest={'seed':750612,'n':len(rows),'hard_n':len(hard),'easy_replay_n':len(replay),
        'kind_counts':dict(Counter(x['kind'] for x in rows)),
        'data_sha256':digest(rows),'source_hard_sha256':digest(hard),'source_easy_sha256':digest(easy),
        'target_source':'independent synthetic event reference, not model outputs',
        'final_or_external_test_used':False}
    write_jsonl('data/round3/train.jsonl',rows)
    write_json('data/round3/manifest.json',manifest)
    return manifest


if __name__=='__main__':print(prepare())
