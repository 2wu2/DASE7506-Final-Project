"""Matched-budget event SFT: ordinary samples vs paired-context sampling.

Pairing changes sampling, not the loss. No claim of contrastive-loss training.
"""
import copy
from fractions import Fraction
import random
from pathlib import Path
from .data import make_case
from .event_tool import compile_events
from .planning import compile_patch
from .io import write_json,write_jsonl,digest

STRATA=['percentage','revision','withdrawal','appointment','combined','clarification']


def pair(rng,family,kind,style):
    c=make_case(rng,family,'combined');initial=c['initial'];supplier=rng.choice(['A','B','C'])
    a=rng.randint(1,3);b=a+rng.choice([1,2]);percent=rng.choice([20,25,40,60,75,80])
    for w in range(a,b+1):initial['capacity'][supplier][w-1]=20*rng.choice([1,2])
    shipment=initial['shipments'][0];original=shipment['arrival_week'];rows=[]
    for v in [0,1]:
        row=copy.deepcopy(c);events={'status':'apply','capacity_events':[],'shipment_events':[]};parts=[]
        prefix=f'Supplier {supplier}, weeks {a}-{b} inclusive'
        def capacity(mode,value):events['capacity_events']=[{'supplier':supplier,'start_week':a,'end_week':b,'mode':mode,'value':value}]
        if kind in {'percentage','combined'}:
            mode='reduce_percent' if v==0 else 'retain_percent';capacity(mode,percent)
            if style=='train':
                phrases=[f'{prefix}: lower NEW-order intake BY {percent}%.' if v==0 else f'{prefix}: lower NEW-order intake TO {percent}% of the original.',
                    f'For {prefix}, remove {percent}% from each original NEW-order ceiling.' if v==0 else f'For {prefix}, keep {percent}% of each original NEW-order ceiling.',
                    f'{prefix}: the NEW-order limit loses {percent} percent of its recorded level.' if v==0 else f'{prefix}: the NEW-order limit retains {percent} percent of its recorded level.']
                parts=[rng.choice(phrases)]
            elif style=='dev':parts=[f'{prefix}: the new NEW-order maximum equals the original maximum minus {percent}% of it.' if v==0 else f'{prefix}: the new NEW-order maximum equals {percent}% times its original maximum.']
            else:parts=[f'The final target for NEW-order intake of {supplier} over weeks {a} through {b} is {100-percent}% of each recorded weekly amount; the lost share is {percent}%.' if v==0 else f'The final target for NEW-order intake of {supplier} over weeks {a} through {b} is {percent}% of each recorded weekly amount; this is the retained share.']
            if kind=='combined':
                sid=initial['shipments'][v]
                events['shipment_events']=[{'shipment_id':sid['id'],'mode':'delay_weeks','value':2}]
                parts.append(f"Separately, move ONLY {sid['id']} two weeks later than its original appointment. Keep its full quantity.")
        elif kind=='revision':
            capacity('reduce_percent',percent if v==0 else 100-percent)
            if style=='train':parts=[f'{prefix}: bulletin 1 reduces NEW-order intake BY {percent}%.']
            elif style=='dev':parts=[f'{prefix}: the first instruction removes {percent}% of baseline NEW-order capacity.']
            else:parts=[f'Initial instruction for {prefix}: NEW-order limits lose {percent}% of their baseline values.']
            if v:parts.append(f'The subsequent authoritative instruction replaces that percentage with a reduction BY {100-percent}% of the ORIGINAL values. Use only this latest instruction, not successive multiplication.')
        elif kind=='withdrawal':
            if style=='train':parts=[f'{prefix}: an interruption alert reduces NEW-order intake BY {percent}%.']
            elif style=='dev':parts=[f'A warning proposed a {percent}% cut to NEW-order capacity for {prefix}.']
            else:parts=[f'An earlier message proposed removing {percent}% from NEW-order ceilings for {prefix}.']
            if v:events['status']='no_change';parts.append('Latest status: the earlier warning was cancelled before implementation; all original values remain in force.')
            else:capacity('reduce_percent',percent);parts.append('Latest status: the warning is confirmed effective with no replacement instruction.')
        elif kind=='appointment':
            arrival=original+1+v;events['shipment_events']=[{'shipment_id':shipment['id'],'mode':'arrival_week','value':arrival}]
            if style=='train':parts=[f"The initial revision moves shipment {shipment['id']} to week {original+1}."]
            elif style=='dev':parts=[f"An appointment for {shipment['id']} was revised to week {original+1}."]
            else:parts=[f"The first replacement appointment for {shipment['id']} is week {original+1}."]
            if v:parts.append(f'The final replacement appointment is week {arrival}. This overrides the preceding appointment; do not add the two week numbers.')
        else:
            if style=='train':parts=[f'{prefix}: the capacity reduction percentage is not yet supplied.']
            elif style=='dev':parts=[f'A reduced NEW-order ceiling is intended for {prefix}, but the numeric percentage is missing.']
            else:parts=[f'For {prefix}, management plans a NEW-order capacity cut whose magnitude remains unspecified.']
            if v:capacity('reduce_percent',percent);parts.append(f'Follow-up clarification supplies the missing reduction: BY {percent}% of each original limit. No information remains missing.')
            else:events['status']='clarify';parts.append('There is no follow-up clarification. Request the missing value and do not invent one.')
        parts.append('All capacity changes concern NEW-order intake. Preserve confirmed quantities, all unmentioned suppliers/weeks, and all unmentioned delivery appointments. Each batch arrives once.')
        patch,_=compile_events(row['initial'],events)
        row.update(id=family+f'-v{v}',family_id=family,kind=kind,stratum=kind,variant=v,notice=' '.join(parts),
            training_target=events,reference=patch,event_facts={'kind':kind,'capacity_values':copy.deepcopy(patch['capacity_updates']),'shipment_values':copy.deepcopy(patch['shipment_updates'])})
        # Independent application of event semantics to check compiler math.
        expected=copy.deepcopy(row['initial'])
        for e in events['capacity_events']:
            for w in range(e['start_week'],e['end_week']+1):
                old=expected['capacity'][e['supplier']][w-1]
                numerator=e['value'] if e['mode']=='retain_percent' else 100-e['value']
                value=Fraction(old*numerator,100);assert value.denominator==1
                expected['capacity'][e['supplier']][w-1]=int(value)
        for e in events['shipment_events']:
            for ship in expected['shipments']:
                if ship['id']==e['shipment_id']:ship['arrival_week']=e['value'] if e['mode']=='arrival_week' else ship['arrival_week']+e['value']
        assert expected==compile_patch(row['initial'],patch)
        rows.append(row)
    return rows


def prepare():
    root=Path('data/intent_sft_v1')
    if (root/'manifest.json').exists():return
    datasets={};paired=[];ordinary=[]
    for layer in STRATA:
        for i in range(50):
            paired+=pair(random.Random(f'75062040:paired:{layer}:{i}'),f'train-intent-paired-{layer}-{i:03d}',layer,'train')
            for v in [0,1]:ordinary.append(pair(random.Random(f'75062040:ordinary:{layer}:{i}:{v}'),f'train-intent-ordinary-{layer}-{i:03d}-{v}',layer,'train')[v])
    datasets.update(ordinary=ordinary,paired=paired)
    for split,n in [('dev',5),('test',10)]:
        rows=[]
        for layer in STRATA:
            for i in range(n):rows+=pair(random.Random(f'75062040:{split}:{layer}:{i}'),f'intent-{split}-{layer}-{i:03d}',layer,split)
        datasets[split]=rows
    for name,rows in datasets.items():
        random.Random('shuffle:'+name).shuffle(rows) if name in {'ordinary','paired'} else None
        write_jsonl(root/f'{name}.jsonl',rows)
    write_json(root/'manifest.json',{'seed':75062040,'n':{s:len(v) for s,v in datasets.items()},
        'sha256':{s:digest(v) for s,v in datasets.items()},'strata':STRATA,
        'train_arms':'same n and semantic strata; ordinary contexts independent, paired context shared across variants',
        'not_contrastive_loss':True,'test_and_dev_have_new_wording':True,'historical_errors_informed_design':True,
        'no_public_evaluation_data_in_training':True})


if __name__=='__main__':prepare()
