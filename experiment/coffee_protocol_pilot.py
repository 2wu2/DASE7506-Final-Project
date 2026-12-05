"""Authored interface calibration cases, not an untouched external benchmark."""
import json
from .coffee_interface import expected_operation,structured_code
from .coffee_reference import solve_reference
from .io import write_json,write_jsonl,digest


def generate():
    rows=[]
    for i in range(2):
        cafe=['cafe1','cafe3'][i];supplier=['supplier1','supplier3'][i];roastery=['roastery2','roastery1'][i]
        kinds=['demand-increase','demand-increase-light','supplier-capacity',
               'supplier-roastery-shipping','supply-roastery','exclusive-roastery-cafe','incompatible-roastery-cafes']
        for kind in kinds:
            q={'TYPE':kind,'VALUE-CAFE':cafe,'VALUE-SUPPLIER':supplier,'VALUE-ROASTERY':roastery,
               'VALUE-NUMBER':17.5 if i==0 else 32.5}
            if kind=='demand-increase':text=f'Increase both light and dark demand at {cafe} by {q["VALUE-NUMBER"]} percent, with every other model value unchanged.'
            elif kind=='demand-increase-light':text=f'Increase only light-coffee demand at {cafe} by {q["VALUE-NUMBER"]} percent. Dark demand and other cafes stay unchanged.'
            elif kind=='supplier-capacity':text=f'Halve the recorded capacity of {supplier}, keeping every other capacity and coefficient unchanged.'
            elif kind=='supplier-roastery-shipping':
                q['VALUE-NUMBER']=4.25 if i==0 else 6.75
                text=f'Set the per-unit shipping cost on the {supplier} to {roastery} lane to {q["VALUE-NUMBER"]}. Change no other lane.'
            elif kind=='supply-roastery':text=f'Forbid all flow from {supplier} to {roastery}, retaining the rest of the coffee network.'
            elif kind=='exclusive-roastery-cafe':text=f'{cafe} must buy only from {roastery}, AND {roastery} must serve only {cafe}. Preserve other model requirements.'
            else:text=f'{roastery} may serve only {cafe}. That cafe may still buy from the other roastery. Preserve other requirements.'
            q['QUESTION']=text;q['raw_question_hash']=f'authored-contract-{kind}'
            patch=expected_operation(q)
            _,data,constraints=structured_code(json.dumps(patch))
            solved=solve_reference(data,constraints)
            q['GT EXEC RESULT']=solved['objective'] if solved['status']=='optimal' else solved['status']
            q['pilot_id']=f'contract-{i}-{kind}';rows.append(q)
    write_jsonl('data/coffee_protocol_pilot_v2.jsonl',rows)
    write_json('data/coffee_protocol_pilot_v2_manifest.json',{'n':len(rows),'sha256':digest(rows),
        'purpose':'post-audit authored protocol calibration, not external test',
        'source':'authored notices on the published coffee model; expected values from reference solver',
        'training_used':False,'external_question_text_copied':False})
    return rows


if __name__=='__main__':print(f'Generated {len(generate())} protocol calibration cases.')
