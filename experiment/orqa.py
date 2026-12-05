"""Pinned ORQA evaluation adapter. No hidden answers or reasoning in prompts."""
import hashlib
import json
from pathlib import Path
import re
from .io import read_jsonl

ROOT=Path('external_benchmarks/orqa')


def dataset(split):
    manifest=json.loads((ROOT/'source_manifest.json').read_text(encoding='utf-8'))
    name='dataset/ORQA_'+('validation' if split=='validation' else 'test')+'.jsonl'
    path=ROOT/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['files'][name]['sha256']
    rows=read_jsonl(path)
    assert len(rows)==(45 if split=='validation' else 1468)
    assert all(len(r['OPTIONS'])==4 and type(r['TARGET_ANSWER']) is int and 0<=r['TARGET_ANSWER']<=3 for r in rows)
    return rows


def conversation(row):
    user='Context: '+row['CONTEXT']+'\nQuestion: '+row['QUESTION']+'\n'
    user+='\n'.join(f'{letter}. {option}' for letter,option in zip('ABCD',row['OPTIONS']))
    return [{'role':'system','content':"Given the context, select the most appropriate answer to the question. Only one option is correct. Answer only A, B, C, or D, without explanation."},
            {'role':'user','content':user}]


def parse_answer(raw):
    match=re.fullmatch(r'\s*(?:Answer:\s*)?\(?([ABCD])\)?[.!]?\s*',raw,re.IGNORECASE)
    return ord(match[1].upper())-ord('A') if match else None


def summarize(rows):
    return {'n':len(rows),'correct':sum(r['correct'] for r in rows),
        'accuracy':sum(r['correct'] for r in rows)/len(rows),
        'parse_valid':sum(r['predicted'] is not None for r in rows),
        'output_tokens':sum(r['usage']['output_tokens'] for r in rows),
        'generation_seconds':sum(r['usage']['seconds'] for r in rows),
        'by_type':{t:{'n':sum(r['question_type']==t for r in rows),'correct':sum(r['question_type']==t and r['correct'] for r in rows)} for t in sorted({r['question_type'] for r in rows})}}
