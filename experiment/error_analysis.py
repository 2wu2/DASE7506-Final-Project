"""Descriptive audit of archived outputs; never used as deployment feedback."""
from collections import Counter
import csv
import json
from pathlib import Path
from .coffee_interface import BASE, expected_operation, canonical
from .evaluation import parse_output
from .io import read_jsonl, write_json, write_jsonl


def operation_errors(predicted, expected):
    p=predicted['operations'][0];e=expected['operations'][0];tags=[]
    if p.get('op')!=e['op']:tags.append('operation_type')
    # Missing fields after selecting a different operation are not separately
    # counted as wrong entities/numbers; compare only shared semantic fields.
    if any(p[k]!=e[k] for k in ['supplier','roastery','cafe','coffee'] if k in p and k in e):tags.append('entity_or_scope')
    if any(p[k]!=e[k] for k in ['factor','value'] if k in p and k in e):tags.append('numeric_value')
    return tags or ['other_operation_mismatch']


def transition(first, final):
    return ('correct' if first else 'wrong')+'_to_'+('correct' if final else 'wrong')


def main():
    out=Path('results/error_analysis_v1')
    questions=json.loads((BASE/'benchmark/QAs/coffee.benchmark.json').read_text())['questions']
    details=[];summary={};collisions=[]
    for method in ['structured','ported_optiguide_restricted']:
        for model in ['base','round3']:
            name=f'{method}_{model}'
            rows=read_jsonl(Path('results/external_coffee_v3_cloud')/name/'predictions.jsonl')
            transitions=Counter();tags=Counter();all_errors=Counter();family=Counter();semantic_transitions=Counter();confusion=Counter()
            for row,q in zip(rows,questions):
                first,final=row['first'],row['final'];transitions[transition(first['answer_match'],final['answer_match'])]+=1
                if method=='structured':semantic_transitions[transition(first['operation_match'],final['operation_match'])]+=1
                for a in row['attempts']:
                    if not a['execution'].get('executable'):all_errors[a['execution'].get('error','unspecified')]+=1
                ex=final['execution'];labels=[];expected=expected_operation(q)
                if method=='structured':
                    predicted_op=ex['patch']['operations'][0]['op'] if ex.get('executable') else '<non_executable>'
                    confusion[expected['operations'][0]['op']+' -> '+predicted_op]+=1
                if not ex.get('executable'):labels=['non_executable']
                elif method=='structured' and not final['operation_match']:labels=operation_errors(ex['patch'],expected)
                elif not final['answer_match']:labels=['executable_answer_mismatch_semantics_unmeasured']
                for label in labels:tags[label]+=1
                if not final['answer_match']:family[row['type']]+=1
                record={'run':name,'id':row['id'],'family_id':row['family_id'],'type':row['type'],
                    'question':q.get('QUESTION',q.get('question','')),'first_correct':first['answer_match'],
                    'final_correct':final['answer_match'],'final_executable':ex.get('executable',False),
                    'final_operation_match':final['operation_match'],'tags':labels,'attempt_count':len(row['attempts']),
                    'expected_operation':expected if method=='structured' else None,
                    'final_execution':ex,'first_raw':first['raw'],'final_raw':final['raw']}
                details.append(record)
                if method=='structured' and final['answer_match'] and not final['operation_match']:
                    collisions.append(record)
            summary[name]={'n':len(rows),'answer_transitions':dict(transitions),
                'structured_operation_transitions':dict(semantic_transitions),
                'final_error_tags_multilabel':dict(tags),'final_answer_errors_by_type':dict(family),
                'all_attempt_execution_errors':dict(all_errors),
                'operation_confusion':dict(confusion),
                'objective_agreement_without_reference_operation':sum(r['run']==name for r in collisions),
                'repairs':sum(len(r['attempts'])>1 for r in rows)}
    for method in ['structured','ported_optiguide_restricted']:
        a=[r for r in details if r['run']==method+'_base']
        b=[r for r in details if r['run']==method+'_round3']
        paired=Counter();ids={'improved':[],'regressed':[]}
        for x,y in zip(a,b):
            assert x['id']==y['id']
            paired[transition(x['final_correct'],y['final_correct'])]+=1
            if x['final_correct']!=y['final_correct']:
                ids['improved' if y['final_correct'] else 'regressed'].append(y['id'])
        summary[method+'_paired_final_model_change']={'transitions':dict(paired),**ids}
    synthetic=[]
    cases={c['id']:c for c in read_jsonl('data/final_arithmetic_v1/test.jsonl')}
    for model in ['base','round3']:
        rows=read_jsonl(f'results/final_evaluation_v1/arithmetic_generalization_{model}/predictions.jsonl')
        counts=Counter();changes=Counter()
        for row in rows:
            f=row['first_score'];s=row['final_score'];changes[transition(f['correct'],s['correct'])]+=1
            if s['correct']:continue
            c=cases[row['id']];labels=[]
            try:
                p=parse_output(row['attempts'][-1]['raw']);e=c['reference']
                if not s['format_valid']:labels.append('schema_or_target')
                else:
                    if p['status']!=e['status']:labels.append('status')
                    pc={(x['supplier'],x['week']):x['capacity'] for x in p['capacity_updates']}
                    ec={(x['supplier'],x['week']):x['capacity'] for x in e['capacity_updates']}
                    if set(pc)!=set(ec):labels.append('capacity_entity_or_week_scope')
                    if any(pc[k]!=ec[k] for k in set(pc)&set(ec)):labels.append('capacity_arithmetic')
                    ps={x['shipment_id']:x['arrival_week'] for x in p['shipment_updates']}
                    es={x['shipment_id']:x['arrival_week'] for x in e['shipment_updates']}
                    if set(ps)!=set(es):labels.append('shipment_entity_or_missing_update')
                    if any(ps[k]!=es[k] for k in set(ps)&set(es)):labels.append('arrival_arithmetic')
            except (ValueError,KeyError,TypeError):labels=['format_or_schema']
            counts.update(labels)
            synthetic.append({'model':model,'id':row['id'],'notice':c['notice'],'reference':c['reference'],
                'raw':row['attempts'][-1]['raw'],'labels':labels,'score':s})
        summary['synthetic_arithmetic_'+model]={'n':len(rows),'answer_transitions':dict(changes),'error_tags_multilabel':dict(counts)}
    write_json(out/'summary.json',summary);write_jsonl(out/'all_coffee_cases.jsonl',details)
    write_jsonl(out/'objective_collisions.jsonl',collisions);write_jsonl(out/'synthetic_errors.jsonl',synthetic)
    with (out/'case_index.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        fields=['run','id','type','first_correct','final_correct','final_executable','final_operation_match','attempt_count','tags']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for r in details:writer.writerow({k:(';'.join(r[k]) if k=='tags' else r[k]) for k in fields})
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
