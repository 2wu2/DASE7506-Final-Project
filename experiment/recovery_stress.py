"""Paired supply-disruption reasoning stress test, not a public benchmark."""
import copy
import random
from pathlib import Path
from .data import make_case,reference_update
from .io import read_jsonl,write_json,write_jsonl,digest
from .planning import compile_patch,solve,check_plan

STRATA=['by_vs_to','varying_limits','revision','withdrawal','delay_replacement','combined_scope']


def generate_pair(rng,family,stratum):
    base=make_case(rng,family,'combined');initial=base['initial']
    supplier=rng.choice(['A','B','C']);start=rng.randint(1,3);end=start+2
    for w in range(start,end+1):initial['capacity'][supplier][w-1]=4*rng.randint(2,5)
    ship=initial['shipments'][0];old=ship['arrival_week'];rows=[]
    for variant in [0,1]:
        c=copy.deepcopy(base);p={'status':'apply','capacity_updates':[],'shipment_updates':[]};parts=[]
        def cap(percent):
            p['capacity_updates']=[{'supplier':supplier,'week':w,'capacity':initial['capacity'][supplier][w-1]*percent//100} for w in range(start,end+1)]
        scope=f'supplier {supplier}, weeks {start} through {end}, inclusive'
        if stratum=='by_vs_to':
            parts=[f'For {scope}, reduce the NEW-order acceptance limit '+('BY 25 percent.' if variant==0 else 'TO 25 percent of its original value.')];cap(75 if variant==0 else 25)
        elif stratum=='varying_limits':
            # Force different old values to test true per-week reading.
            for w in range(start,end+1):c['initial']['capacity'][supplier][w-1]=4*(2+(w-start)%3)
            fraction=50 if variant==0 else 75
            p['capacity_updates']=[{'supplier':supplier,'week':w,'capacity':c['initial']['capacity'][supplier][w-1]*fraction//100} for w in range(start,end+1)]
            parts=[f'For {scope}, retain {fraction}% of EACH individual week\'s recorded NEW-order limit. The weeks have different recorded limits; do not copy one week\'s computed answer to another.']
        elif stratum=='revision':
            parts=[f'Bulletin 1: for {scope}, reduce NEW-order acceptance BY 25 percent.']
            if variant:parts.append(f'Bulletin 2, issued later: the previous percentage is superseded. For the SAME supplier and weeks, the final reduction is BY 50 percent of the ORIGINAL model limits. Apply the latest bulletin only; do not compound the two reductions.')
            cap(50 if variant else 75)
        elif stratum=='withdrawal':
            parts=[f'Initial alert: for {scope}, reduce NEW-order limits BY 50 percent.']
            if variant:
                parts.append('Final bulletin: this entire alert is withdrawn before taking effect. The original recorded model remains valid; no replacement change is announced.')
                p['status']='no_change'
            else:parts.append('Final confirmation: this alert remains in effect.');cap(50)
        elif stratum=='delay_replacement':
            parts=[f'First appointment update: shipment {ship["id"]} moves from original week {old} to week {old+1}.']
            if variant:parts.append(f'Latest appointment update: replace the preceding appointment with week {old+2}. This is the final arrival week, not an additional delay. Deliver the batch once only.')
            p['shipment_updates']=[{'shipment_id':ship['id'],'arrival_week':old+1+variant}]
        else:
            parts=[f'For {scope}, reduce only NEW-order acceptance BY 25 percent. Confirmed quantities are not reduced.'];cap(75)
            target=initial['shipments'][variant]
            parts.append(f'Independently, reschedule ONLY {target["id"]} to week {target["arrival_week"]+2}; replace its old appointment and preserve its quantity. Do not shift other batches from the same supplier.')
            p['shipment_updates']=[{'shipment_id':target['id'],'arrival_week':target['arrival_week']+2}]
        parts.append('Preserve every supplier/week and shipment value not changed by the effective final bulletin. All capacity references mean NEW-order acceptance, not confirmed batch quantities.')
        c.update(id=f'{family}-v{variant}',family_id=family,kind=stratum,stratum=stratum,variant=variant,
            oracle_parameters={'supplier':supplier,'start':start,'end':end,'stratum':stratum,'variant':variant},
            notice=' '.join(parts),reference=p,event_facts={'kind':stratum,
                'capacity_values':copy.deepcopy(p['capacity_updates']),'shipment_values':copy.deepcopy(p['shipment_updates'])})
        rows.append(c)
    return rows


def reference_model(case):
    """Independent semantic reference; does not read reference patch/event values."""
    m=copy.deepcopy(case['initial']);f=case['oracle_parameters'];layer=f['stratum'];variant=f['variant']
    ratios={'by_vs_to':(3,1) if variant==0 else (1,1),'varying_limits':(2,1) if variant==0 else (3,1),
            'revision':(3,1) if variant==0 else (2,1),'withdrawal':None if variant else (2,1),'combined_scope':(3,1)}
    # All retained fractions are expressed over four, independently of cap().
    if layer in ratios and ratios[layer] is not None:
        numerator=ratios[layer][0]
        for w in range(f['start'],f['end']+1):m['capacity'][f['supplier']][w-1]=m['capacity'][f['supplier']][w-1]*numerator/4
    if layer=='delay_replacement':m['shipments'][0]['arrival_week']+=1+variant
    if layer=='combined_scope':m['shipments'][variant]['arrival_week']+=2
    return m


def prepare(force=False):
    root=Path('data/recovery_stress_v1')
    if (root/'manifest.json').exists() and not force:return
    if force:assert not Path('results/recovery_stress_v1/status.json').exists(),'Cannot regenerate evaluated data.'
    datasets={}
    for split,pairs_per_stratum in [('dev',2),('test',10)]:
        rng=random.Random(f'75062030:{split}');rows=[]
        for layer in STRATA:
            for i in range(pairs_per_stratum):rows+=generate_pair(rng,f'recovery-stress-{split}-{layer}-{i:03d}',layer)
        write_jsonl(root/f'{split}.jsonl',rows);datasets[split]=rows
    write_json(root/'manifest.json',{'seed':75062030,'strata':STRATA,'n':{s:len(v) for s,v in datasets.items()},
        'families':{s:len({r['family_id'] for r in v}) for s,v in datasets.items()},
        'sha256':{s:digest(v) for s,v in datasets.items()},'kind':'paired authored supply disruption reasoning stress test',
        'public_official_benchmark':False,'historical_error_informed':True,'no_training':True})


def decision_metrics(case,patch):
    result={'plan_eligible':True,'plan_generated':False,'reference_feasible':False,'relative_cost_gap':None,'protected_components_preserved':False}
    if patch is None:return result
    try:
        updated=compile_patch(case['initial'],patch);initial=case['initial'];expected=reference_model(case)
        targets={(x['supplier'],x['week']) for x in case['reference']['capacity_updates']}
        batches={x['shipment_id'] for x in case['reference']['shipment_updates']}
        preserved=all(updated['capacity'][s][w-1]==initial['capacity'][s][w-1] for s in initial['capacity'] for w in range(1,initial['weeks']+1) if (s,w) not in targets)
        preserved &= all(a['quantity']==b['quantity'] and a['supplier']==b['supplier'] and (a['id'] in batches or a['arrival_week']==b['arrival_week']) for a,b in zip(updated['shipments'],initial['shipments']))
        result['protected_components_preserved']=bool(preserved)
        solution=solve(updated);result['plan_generated']=bool(solution['success'])
        if solution['success']:
            result['reference_feasible']=check_plan(expected,solution['plan'])['feasible']
            if result['reference_feasible']:
                optimum=solve(expected);assert optimum['success']
                result['relative_cost_gap']=(solution['objective']-optimum['objective'])/max(abs(optimum['objective']),1e-9)
    except (ValueError,KeyError,TypeError):pass
    return result


if __name__=='__main__':prepare()
