"""Auditable intermediate computations; no reference labels in prompts/checks."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
from .data import make_case, reference_update
from .evaluation import parse_output, score, summarize
from .io import read_jsonl, write_json, write_jsonl, digest
from .planning import compile_patch
from .prompts import system_prompt

RECORDS='''Return exactly {"patch":<the required patch>,"checks":[<one record per update>]}.
For every capacity update record: {"target":"capacity","supplier":"A","week":2,"old":12,"numerator":3,"denominator":4,"new":9,"evidence":"exact substring from the notice"}.
Compute new = old * numerator / denominator using the actual recorded capacity in THAT week. Reduce BY p% retains (100-p)/100; retain p% uses p/100. Values must be integral; do not round or invent numbers.
For every shipment update record: {"target":"shipment","shipment_id":"S1","old":2,"delta":2,"new":4,"evidence":"exact substring from the notice"}.
Compute new = old arrival week + delay. Copy old values from the original model, never from a prior calculation. The patch values must match the computed new values. Quote a relevant exact notice substring for each record. Use empty checks for clarify/no_change. No prose or Python.'''


def prepare():
    root=Path('data/reasoning_v1')
    if (root/'manifest.json').exists():return
    strata=['retain','reduce','varying','delay','combined','status']
    all_rows={}
    for split,n in [('dev',24),('test',120)]:
        rng=random.Random(f'75062026:{split}');rows=[]
        for i in range(n):
            layer=strata[i%6];kind={'retain':'capacity','reduce':'capacity','varying':'capacity','delay':'delay','combined':'combined','status':'ambiguous'}[layer]
            if layer=='status' and (i//6)%2:kind='irrelevant'
            c=make_case(rng,f'reasoning-v1-{split}-{i:04d}',kind)
            initial=c['initial'];parts=[];patch={'status':'apply','capacity_updates':[],'shipment_updates':[]}
            if kind in {'capacity','combined'}:
                supplier=rng.choice(['A','B','C']);start=rng.randint(1,3);end=start+rng.choice([1,2])
                numerator,denominator=rng.choice([(1,2),(3,4),(1,4)])
                olds=[4*rng.randint(2,5) for _ in range(end-start+1)]
                if layer!='varying':olds=[olds[0]]*len(olds)
                for w,old in zip(range(start,end+1),olds):
                    initial['capacity'][supplier][w-1]=old
                    patch['capacity_updates'].append({'supplier':supplier,'week':w,'capacity':old*numerator//denominator})
                percent=100*numerator//denominator
                if layer in {'reduce','combined'}:
                    parts.append(f'For supplier {supplier}, reduce NEW-order acceptance capacity BY {100-percent}% in weeks {start} through {end}, inclusive. Compute from the recorded limit of each individual week.')
                else:parts.append(f'Supplier {supplier} retains {percent}% of its recorded NEW-order acceptance capacity for weeks {start} through {end}, inclusive. Use each week\'s own old limit.')
                parts.append('Keep all confirmed shipment quantities and all other suppliers and weeks unchanged.')
            if kind in {'delay','combined'}:
                ship=rng.choice(initial['shipments']);delta=rng.choice([1,2]);arrival=ship['arrival_week']+delta
                patch['shipment_updates']=[{'shipment_id':ship['id'],'arrival_week':arrival}]
                parts.append(f"Reschedule shipment {ship['id']} to {delta} weeks after its recorded arrival. Replace the original appointment; deliver the same quantity exactly once. All other appointments remain unchanged.")
                if kind=='delay':parts.append('Do not change any NEW-order capacities.')
            if kind=='ambiguous':
                patch['status']='clarify'
                parts=['A supplier announces a reduction in NEW-order capacity, but neither the supplier identity nor the percentage nor the affected weeks is supplied. Request the missing information before changing the model. No delivery change is confirmed.']
            if kind=='irrelevant':
                patch['status']='no_change'
                parts=['The previously reported interruption has been withdrawn. All recorded capacities and delivery dates remain in force. Do not apply the withdrawn update.']
            c.update(notice=' '.join(parts),reference=patch,stratum=layer)
            # Variable per-week targets require a reference updater independent of
            # the old single-scalar event-facts implementation. Store only facts.
            c['event_facts']={'kind':kind,'capacity_values':[dict(x) for x in patch['capacity_updates']],
                              'shipment_values':[dict(x) for x in patch['shipment_updates']]}
            rows.append(c)
        write_jsonl(root/f'{split}.jsonl',rows);all_rows[split]=rows
    write_json(root/'manifest.json',{'seed':75062026,'n':{k:len(v) for k,v in all_rows.items()},
        'sha256':{k:digest(v) for k,v in all_rows.items()},'strata':strata,
        'purpose':'new synthetic reasoning evaluation after historical error analysis; no training',
        'not_blind_to_task_design':True})


def conversation(case,style,previous=None,feedback=None):
    system=system_prompt('v2')
    if style=='records':system+='\nThe previous instruction to use three top-level keys describes the PATCH only. The response is the following wrapper.\n'+RECORDS
    user='Original model:\n'+json.dumps(case['initial'],separators=(',',':'))+'\nNotice:\n'+case['notice']
    messages=[{'role':'system','content':system},{'role':'user','content':user}]
    if previous is not None:messages += [{'role':'assistant','content':previous},{'role':'user','content':'Verification feedback: '+feedback+'\nReturn the complete corrected response in the same schema.'}]
    return messages


def decode(case,raw,style):
    obj=parse_output(raw)
    if style=='direct':compile_patch(case['initial'],obj);return obj
    if not isinstance(obj,dict) or set(obj)!={'patch','checks'} or not isinstance(obj['checks'],list):raise ValueError('Use exactly patch and checks (an array).')
    compile_patch(case['initial'],obj['patch']);return obj['patch']


def feedback(case,raw,style):
    try:
        patch=decode(case,raw,style)
        if style=='direct':return None
        checks=parse_output(raw)['checks'];seen={};wanted={}
        for x in patch['capacity_updates']:wanted[('capacity',x['supplier'],x['week'])]=x['capacity']
        for x in patch['shipment_updates']:wanted[('shipment',x['shipment_id'])]=x['arrival_week']
        for check in checks:
            if not isinstance(check,dict):raise ValueError('Each check must be an object.')
            evidence=check.get('evidence')
            if not isinstance(evidence,str) or not evidence.strip() or evidence not in case['notice']:raise ValueError('Evidence must be a nonempty exact notice substring.')
            if check.get('target')=='capacity':
                if set(check)!={'target','supplier','week','old','numerator','denominator','new','evidence'}:raise ValueError('Incorrect capacity record keys.')
                key=('capacity',check['supplier'],check['week'])
                if key not in wanted:raise ValueError('Record does not target a capacity update.')
                old=case['initial']['capacity'][check['supplier']][check['week']-1]
                if any(type(check[k]) is not int for k in ['old','numerator','denominator','new']):raise ValueError('Calculation operands must be integers.')
                if check['denominator']<=0 or check['numerator']<0:raise ValueError('Invalid multiplier.')
                calculated=Fraction(old*check['numerator'],check['denominator'])
            elif check.get('target')=='shipment':
                if set(check)!={'target','shipment_id','old','delta','new','evidence'}:raise ValueError('Incorrect shipment record keys.')
                key=('shipment',check['shipment_id'])
                if key not in wanted:raise ValueError('Record does not target a shipment update.')
                old=next(x['arrival_week'] for x in case['initial']['shipments'] if x['id']==check['shipment_id'])
                if any(type(check[k]) is not int for k in ['old','delta','new']):raise ValueError('Calculation operands must be integers.')
                calculated=old+check['delta']
            else:raise ValueError('Unknown calculation target.')
            if check['old']!=old:raise ValueError('Old value must equal the original input value.')
            if calculated!=check['new']:raise ValueError('Arithmetic result does not match the stated operands.')
            if check['new']!=wanted[key]:raise ValueError('Calculation result differs from patch value.')
            if key in seen:raise ValueError('Duplicate calculation record.')
            seen[key]=True
        if set(seen)!=set(wanted):raise ValueError('Provide exactly one calculation record per patch update.')
        return None
    except (ValueError,KeyError,TypeError,IndexError,StopIteration) as exc:return f'{type(exc).__name__}: {exc}'


def evaluate(case,raw,style):
    try:patch=decode(case,raw,style);text=json.dumps(patch)
    except (ValueError,KeyError,TypeError):text='INVALID'
    # Existing scoring uses the independently applied event facts below.
    result=score(case,text)
    result['record_check_valid']=feedback(case,raw,style) is None
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');a=p.parse_args()
    if a.prepare:prepare();print('Reasoning datasets prepared.')


if __name__=='__main__':main()
