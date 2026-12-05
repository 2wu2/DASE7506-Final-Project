"""Pre-specified arithmetic generalization test; never a training source.

Authored after development results, before evaluating either selected model.
Tests new arithmetic operation/range, three-week windows, supplier C and longer
delays. These are controlled synthetic shifts, not a real-world benchmark.
"""
import random
from pathlib import Path
from .data import make_case
from .io import digest,read_jsonl,write_json,write_jsonl


def generate(root='data/final_arithmetic_v1'):
    root=Path(root)
    if (root/'manifest.json').exists():
        return read_jsonl(root/'test.jsonl')
    rng=random.Random(750613)
    rows=[]
    kinds=['capacity','delay','combined','capacity','ambiguous','irrelevant']
    for i in range(120):
        kind=kinds[i%6]
        c=make_case(rng,f'final-arithmetic-{i:04d}',kind)
        f=c['event_facts']
        parts=[]
        if kind in {'capacity','combined'}:
            supplier=rng.choice(['A','B','C'])
            start=rng.randint(1,3);end=start+2
            original=4*rng.randint(2,4);target=3*original//4
            for w in range(start,end+1):c['initial']['capacity'][supplier][w-1]=original
            f.update(supplier=supplier,start=start,end=end,capacity=target)
            c['reference']['capacity_updates']=[{'supplier':supplier,'week':w,'capacity':target} for w in range(start,end+1)]
            if i%2:
                parts.append(f'During weeks {start} through {end}, inclusive, reduce the recorded NEW-order acceptance limit of supplier {supplier} by 25 percent. The remaining limit is not 25 percent of the old value. All committed shipment quantities stay fixed.')
            else:
                parts.append(f'Supplier {supplier} will retain three quarters of its recorded NEW-order acceptance limit in every week from {start} through {end}, inclusive. Calculate each revised ceiling from the recorded value. Do not scale confirmed shipment quantities.')
            parts.append('Restore the recorded ceiling outside that interval; preserve other suppliers.')
        if kind in {'delay','combined'}:
            sid=rng.choice(['S1','S2'])
            ship=next(x for x in c['initial']['shipments'] if x['id']==sid)
            arrival=ship['arrival_week']+3
            f.update(shipment_id=sid,new_arrival=arrival)
            c['reference']['shipment_updates']=[{'shipment_id':sid,'arrival_week':arrival}]
            parts.append(f'Reschedule only {sid} to three weeks after its currently recorded arrival week. This replaces its old appointment: deliver its original quantity once only. All other shipment appointments remain unchanged.')
        if kind=='ambiguous':
            parts.append(f'Supplier {f["supplier"]} announces that NEW-order acceptance will be reduced by a percentage that has not yet been specified. The model records the old limits, but the percentage reduction is unknown. Obtain the missing percentage before amending any numeric limit. No shipment has been rescheduled.')
        if kind=='irrelevant':
            parts.append('A warehouse interruption alert for supplier A was explicitly withdrawn before becoming effective. The supplier confirms every NEW-order limit, shipment quantity and delivery date remains exactly as recorded. Do not act on the withdrawn alert.')
        parts.append('Preserve every value not amended by this notice.')
        c['notice']=' '.join(parts)
        rows.append(c)
    assert len(rows)==120 and all(not x['family_id'].startswith('train-') for x in rows)
    write_jsonl(root/'test.jsonl',rows)
    write_json(root/'manifest.json',{'seed':750613,'n':len(rows),'data_sha256':digest(rows),
        'purpose':'controlled synthetic arithmetic generalization test, authored after development',
        'new_conditions':['retain 75% / reduce BY 25%','three-week capacity window',
                          'supplier C included','capacity targets 6,9,12','three-week shipment delay'],
        'frozen_before_model_evaluation':True,'not_industrial_data':True})
    return rows


if __name__=='__main__':print(f'Prepared {len(generate())} frozen arithmetic generalization cases.')
