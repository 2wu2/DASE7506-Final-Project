"""Fresh instances with paired canonical/rewritten notices, frozen models."""
import copy
import random
from pathlib import Path
from .intent_sft_data import pair,STRATA
from .io import write_json,write_jsonl,digest


def rewritten(c,form):
    events=c['training_target'];kind=c['stratum'];parts=[]
    cap=events['capacity_events'];ships=events['shipment_events']
    if events['status']=='clarify':
        prefix=c['notice'].split('There is no follow-up clarification.')[0].strip()
        endings=['No numeric clarification has arrived. Ask for the missing magnitude before amending the planning data.',
                 'The magnitude remains unknown at decision time. Keep the model unchanged pending a clarification request.',
                 'The update cannot be quantified yet; request the percentage instead of choosing a value.']
        parts=[prefix,endings[form]]
    elif events['status']=='no_change':
        history=c['notice'].split('Latest status:')[0].strip()
        endings=['Final instruction: rescind the earlier proposal in full. None of it became effective; the stored plan inputs remain valid.',
                 'The warning was revoked before implementation, with no replacement amendment. Continue using the original inputs.',
                 'Cancel the proposed interruption update. All original limits and appointments stay in force.']
        parts=[history,endings[form]]
    else:
        if cap:
            e=cap[0];s=e['supplier'];a=e['start_week'];b=e['end_week'];value=e['value']
            scope=f'supplier {s} during weeks {a} to {b}, both endpoints included'
            if e['mode']=='reduce_percent':
                texts=[f'For {scope}, cut the ceiling on fresh orders BY {value}% against each original weekly ceiling.',
                       f'For {scope}, {value}% of the original weekly order-taking capacity is lost; the remainder is available.',
                       f'For {scope}, the new ceiling for incoming orders is {100-value}% of the baseline in that particular week.']
            else:
                texts=[f'For {scope}, the ceiling on fresh orders becomes {value}% of each original weekly ceiling.',
                       f'For {scope}, only {value} out of every 100 units of original order-taking availability remain.',
                       f'For {scope}, the cut in new-order headroom is {100-value}% of its original amount.']
            if kind=='revision' and c['variant']==1:
                parts.append(f'Obsolete bulletin: reduce the new-order capacity of {s} BY {100-value}% in weeks {a}-{b}.')
                parts.append('Replacement bulletin, which supersedes that percentage rather than compounding it: '+texts[form])
            else:parts.append(texts[form])
            if kind=='withdrawal':parts.append('This is the confirmed effective instruction; it has not been revoked.')
            if kind=='clarification':parts.insert(0,'The first message omitted a percentage. The numeric instruction below is the authoritative follow-up that supplies it.')
        if ships:
            e=ships[0];sid=e['shipment_id'];value=e['value']
            if e['mode']=='arrival_week':
                prior=value-1
                if c['variant']==1:
                    texts=[f'Consignment {sid}: provisional receipt in week {prior}; corrected and final receipt in week {value}. The correction replaces the provisional slot.',
                           f'Transport desk update for delivery batch {sid}: disregard its week-{prior} booking and book its sole arrival in week {value}.',
                           f'For {sid}, supersede the earlier week {prior} appointment with week {value} as the only final arrival week.']
                else:
                    texts=[f'Consignment {sid} has one updated receiving slot: week {value}, replacing its original slot.',
                           f'Transport desk update: delivery batch {sid} is now booked to arrive once in week {value}.',
                           f'For {sid}, use week {value} as the sole revised arrival appointment instead of the original week.']
            else:
                texts=[f'Move consignment {sid} {value} weeks later than its ORIGINAL scheduled arrival, delivering the full batch once.',
                       f'For delivery batch {sid}, add {value} weeks to its stored arrival week and replace the old booking.',
                       f'The sole receipt of {sid} is postponed by {value} weeks relative to the baseline appointment; its quantity is unchanged.']
            parts.append(texts[form])
    parts.append('Use the latest effective instruction. Preserve every unmentioned input. Order-taking limits and committed delivery quantities are separate; every delivery quantity stays fixed.')
    return ' '.join(parts)


def prepare():
    root=Path('data/transfer_wording_v1')
    if (root/'manifest.json').exists():return
    canonical=[];paraphrase=[]
    for kind in STRATA:
        for i in range(10):
            rows=pair(random.Random(f'75062050:{kind}:{i}'),f'transfer-wording-{kind}-{i:03d}',kind,'test')
            for c in rows:
                c['source_case_id']=c['id'];canonical.append(c)
                r=copy.deepcopy(c);r['notice']=rewritten(c,i%3);r['id']=c['id']+'-rewrite';paraphrase.append(r)
    write_jsonl(root/'canonical.jsonl',canonical);write_jsonl(root/'paraphrase.jsonl',paraphrase)
    write_json(root/'manifest.json',{'seed':75062050,'n_per_wording':120,'semantic_pairs':60,
        'sha256':{'canonical':digest(canonical),'paraphrase':digest(paraphrase)},
        'variants_per_stratum':3,'fresh_initial_instances':True,'same_reference_per_wording_pair':True,
        'kind':'authored paired wording-transfer audit, not official or industrial benchmark',
        'designed_after_historical_error_analysis':True,'no_tuning_or_training_on_this_data':True})


if __name__=='__main__':prepare()
