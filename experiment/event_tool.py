"""LLM extracts event intent; deterministic tool reads old values and computes.

No reference labels, executable generated code or arithmetic eval are used.
"""
from fractions import Fraction
import json
import random
from pathlib import Path
from .data import make_case
from .evaluation import parse_output
from .planning import compile_patch,PatchError
from .prompts import system_prompt
from .io import read_jsonl,write_json,write_jsonl,digest

SYSTEM='''Extract the disruption events for the supplied procurement model. Return ONLY one JSON object, no prose:
{"status":"apply|clarify|no_change","capacity_events":[{"supplier":"A","start_week":2,"end_week":4,"mode":"reduce_percent","value":25}],"shipment_events":[{"shipment_id":"S1","mode":"delay_weeks","value":2}]}
These are the ONLY three top-level keys. Use the actual entities and numbers, not the example values.
For capacity: mode reduce_percent means a reduction BY value%; retain_percent means keep value% of the original; set means replace by value units. Record the inclusive week range, not one event per week. Do NOT calculate new capacities. The calculator reads each week's original value itself.
For shipments: delay_weeks means add value weeks to the original arrival; arrival_week means replace the arrival week. Record each shipment once. Preserve shipment quantities and unrelated parameters.
apply means at least one definite model change; clarify means missing information needed to specify any change, with empty event arrays; no_change means no effective change, with empty event arrays. A definite delay is apply. A withdrawn alert is no_change.
Return exactly the keys shown for each event. No old/new values, checks, evidence fields, formulas or Python. Values and weeks must be integers.'''


def compile_events(initial,events):
    required={'status','capacity_events','shipment_events'}
    if not isinstance(events,dict) or set(events)!=required:raise PatchError('Use exactly status, capacity_events, shipment_events.')
    if events['status'] not in {'apply','clarify','no_change'}:raise PatchError('Invalid status.')
    for name in ['capacity_events','shipment_events']:
        if not isinstance(events[name],list) or len(events[name])>6:raise PatchError('Event arrays must have at most six entries.')
    if events['status']!='apply' and (events['capacity_events'] or events['shipment_events']):raise PatchError('clarify/no_change must have empty event arrays.')
    patch={'status':events['status'],'capacity_updates':[],'shipment_updates':[]};trace=[]
    for e in events['capacity_events']:
        if not isinstance(e,dict) or set(e)!={'supplier','start_week','end_week','mode','value'}:raise PatchError('Incorrect capacity event keys.')
        s,a,b,mode,value=(e[k] for k in ['supplier','start_week','end_week','mode','value'])
        if not isinstance(s,str) or s not in initial['capacity']:raise PatchError('Unknown supplier.')
        if type(a) is not int or type(b) is not int or not 1<=a<=b<=initial['weeks']:raise PatchError('Invalid inclusive week range.')
        if type(value) is not int or value<0:raise PatchError('Event value must be a nonnegative integer.')
        if mode not in {'reduce_percent','retain_percent','set'}:raise PatchError('Unknown capacity mode.')
        if mode!='set' and value>100:raise PatchError('Percentage must be between zero and 100.')
        for w in range(a,b+1):
            old=initial['capacity'][s][w-1]
            new=Fraction(value) if mode=='set' else Fraction(old*(100-value if mode=='reduce_percent' else value),100)
            if new.denominator!=1:raise PatchError('Nonintegral result: no implicit rounding is allowed.')
            patch['capacity_updates'].append({'supplier':s,'week':w,'capacity':int(new)})
            trace.append({'target':'capacity','supplier':s,'week':w,'old':old,'mode':mode,'operand':value,'new':int(new)})
    for e in events['shipment_events']:
        if not isinstance(e,dict) or set(e)!={'shipment_id','mode','value'}:raise PatchError('Incorrect shipment event keys.')
        sid,mode,value=e['shipment_id'],e['mode'],e['value']
        if not isinstance(sid,str):raise PatchError('Shipment id must be a string.')
        ship=next((s for s in initial['shipments'] if s['id']==sid),None)
        if ship is None:raise PatchError('Unknown shipment.')
        if type(value) is not int or value<0 or mode not in {'delay_weeks','arrival_week'}:raise PatchError('Invalid shipment mode/value.')
        new=ship['arrival_week']+value if mode=='delay_weeks' else value
        patch['shipment_updates'].append({'shipment_id':sid,'arrival_week':new})
        trace.append({'target':'shipment','shipment_id':sid,'old':ship['arrival_week'],'mode':mode,'operand':value,'new':new})
    if events['status']=='apply' and not (patch['capacity_updates'] or patch['shipment_updates']):raise PatchError('apply requires at least one event.')
    compile_patch(initial,patch)
    return patch,trace


def decode(case,raw,method):
    obj=parse_output(raw)
    if method=='direct':compile_patch(case['initial'],obj);return obj,[]
    if method!='calculator':raise ValueError('Unknown method.')
    return compile_events(case['initial'],obj)


def feedback(case,raw,method):
    try:decode(case,raw,method);return None
    except (ValueError,KeyError,TypeError,IndexError) as exc:return f'{type(exc).__name__}: {exc}'


def conversation(case,method,previous=None,error=None):
    messages=[{'role':'system','content':system_prompt('v2') if method=='direct' else SYSTEM},
        {'role':'user','content':'Original model:\n'+json.dumps(case['initial'],separators=(',',':'))+'\nNotice:\n'+case['notice']}]
    if previous is not None:messages += [{'role':'assistant','content':previous},{'role':'user','content':'Tool feedback: '+error+'\nReturn the corrected complete JSON in the originally requested schema.'}]
    return messages


def prepare():
    root=Path('data/event_tool_v1')
    if (root/'manifest.json').exists():return
    strata=['retain','reduce','varying','delay','combined','status'];sets={}
    for split,n in [('dev',24),('test',120)]:
        rng=random.Random(f'75062028:{split}');rows=[]
        for i in range(n):
            layer=strata[i%6];kind='delay' if layer=='delay' else 'combined' if layer=='combined' else ('ambiguous' if (i//6)%2==0 else 'irrelevant') if layer=='status' else 'capacity'
            c=make_case(rng,f'event-tool-v1-{split}-{i:04d}',kind);p={'status':'apply','capacity_updates':[],'shipment_updates':[]};parts=[]
            if kind in {'capacity','combined'}:
                s=rng.choice(['A','B','C']);a=rng.randint(1,3);b=a+rng.choice([1,2]);percent=rng.choice([25,50,75]);old=4*rng.randint(2,5)
                for w in range(a,b+1):
                    value=4*(2+(w-a+i)%4) if layer=='varying' else old
                    c['initial']['capacity'][s][w-1]=value
                    p['capacity_updates'].append({'supplier':s,'week':w,'capacity':value*percent//100})
                if layer in {'reduce','combined'}:parts.append(f'During weeks {a} through {b}, inclusive, supplier {s} reduces NEW-order intake capacity BY {100-percent} percent. Compute from each week\'s own recorded limit.')
                else:parts.append(f'In weeks {a} through {b}, inclusive, supplier {s} retains {percent} percent of each week\'s originally recorded NEW-order intake limit.')
                parts.append('All other weeks and suppliers remain as recorded. Confirmed shipment quantities are unchanged.')
            if kind in {'delay','combined'}:
                ship=rng.choice(c['initial']['shipments']);delta=rng.choice([1,2])
                p['shipment_updates']=[{'shipment_id':ship['id'],'arrival_week':ship['arrival_week']+delta}]
                parts.append(f"Shipment {ship['id']} now arrives {delta} weeks later than its recorded appointment, with unchanged quantity, once only. Other shipment appointments stay fixed.")
                if kind=='delay':parts.append('All NEW-order capacity limits remain unchanged.')
            if kind=='ambiguous':p['status']='clarify';parts=['A NEW-order capacity reduction is announced, but the supplier, percentage and affected weeks are unspecified. Request these missing details; do not invent an amendment. No shipment change is confirmed.']
            if kind=='irrelevant':p['status']='no_change';parts=['The interruption notice has been withdrawn before taking effect. Every recorded capacity, shipment quantity and appointment remains unchanged.']
            c.update(notice=' '.join(parts),reference=p,stratum=layer,event_facts={'kind':kind,'capacity_values':[dict(x) for x in p['capacity_updates']],'shipment_values':[dict(x) for x in p['shipment_updates']]})
            rows.append(c)
        write_jsonl(root/f'{split}.jsonl',rows);sets[split]=rows
    write_json(root/'manifest.json',{'seed':75062028,'n':{k:len(v) for k,v in sets.items()},'sha256':{k:digest(v) for k,v in sets.items()},'strata':strata,'historical_errors_informed_design':True,'no_training':True})


if __name__=='__main__':prepare()
