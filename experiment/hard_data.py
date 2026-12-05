"""Additional development/training distribution after the first SFT result.

Arithmetic variants are motivated by observed development failures. No claim of
untouched generalization is made. Original test/ood files are never accessed.
"""
import random
from pathlib import Path
from .data import make_case
from .io import digest, write_json, write_jsonl


def generate(root='data/hard_v1', seed=750610):
    root = Path(root)
    manifest = {'seed': seed, 'purpose': 'post_pilot_training_development',
                'shared_wording_templates_across_splits': True, 'files': {}}
    kinds = ['capacity', 'delay', 'combined', 'ambiguous', 'irrelevant']
    for split, n in [('train', 240), ('validation', 60)]:
        rng = random.Random(f'{seed}:{split}')
        rows = []
        for i in range(n):
            kind = kinds[i % len(kinds)]
            variant = (i // len(kinds)) % 3
            c = make_case(rng, f'{split}-hard-{i:04d}', kind)
            f, initial = c['event_facts'], c['initial']
            parts = []
            if kind in {'capacity', 'combined'}:
                s, start, end, target = f['supplier'], f['start'], f['end'], f['capacity']
                if variant == 0:
                    for w in range(start, end + 1):
                        initial['capacity'][s][w-1] = 2 * target
                    parts.append(f'For weeks {start} through {end} inclusive, halve supplier {s}\'s recorded NEW-order intake ceiling. Compute each revised limit from the model; do not change already confirmed quantities.')
                elif variant == 1:
                    reduction = rng.randint(1, 5)
                    for w in range(start, end + 1):
                        initial['capacity'][s][w-1] = target + reduction
                    parts.append(f'Reduce supplier {s}\'s recorded NEW-order ceiling BY {reduction} units in each week from {start} to {end}, not TO {reduction}. Confirmed shipment quantities are unchanged.')
                else:
                    parts.append(f'The temporary NEW-order ceiling for supplier {s} is {target} units in each of weeks {start} and {end}. Other suppliers and weeks are unaffected.')
            if kind in {'delay', 'combined'}:
                sid = f['shipment_id']
                ship = next(x for x in initial['shipments'] if x['id'] == sid)
                delay = rng.choice([1, 2])
                arrival = ship['arrival_week'] + delay
                f['new_arrival'] = arrival
                c['reference']['shipment_updates'][0]['arrival_week'] = arrival
                other = next(x['id'] for x in initial['shipments'] if x['id'] != sid)
                parts.append(f'Only confirmed batch {sid} arrives {delay} weeks later than its recorded week. A draft about {other} is cancelled: leave {other} unchanged. Deliver every batch exactly once, with unchanged quantities.')
            if kind == 'ambiguous':
                parts.append(f'Supplier {f["supplier"]} reports a reduced NEW-order intake ceiling, but neither its revised value nor a numeric reduction has been provided. Ask for clarification. Delivery dates remain unchanged.')
            elif kind == 'irrelevant':
                parts.append(rng.choice([
                    'Supplier A changes its billing contact. All order-intake ceilings, shipment dates and quantities remain unchanged.',
                    'A draft proposing a shipment delay was withdrawn. Every delivery and NEW-order limit remains exactly as recorded.',
                    'Supplier B announces a new logo. There is explicitly no change to acceptance limits or confirmed deliveries.'
                ]))
            parts.append('Preserve every planning value not explicitly amended; temporary ceilings expire after the stated window.')
            c['notice'] = ' '.join(parts)
            c['development_variant'] = variant
            rows.append(c)
        write_jsonl(root / f'{split}.jsonl', rows)
        manifest['files'][split] = {'n': n, 'sha256': digest(rows)}
    write_json(root / 'manifest.json', manifest)
    return manifest


if __name__ == '__main__':
    print(generate())
