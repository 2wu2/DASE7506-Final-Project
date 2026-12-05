"""Post-hoc patch-only diagnostic. Does NOT replace frozen primary scores."""
from collections import Counter
import json
from pathlib import Path
from .evaluation import parse_output,score
from .io import read_jsonl,write_json
from .planning import compile_patch


def main():
    root=Path('results/reasoning_v1');cases={c['id']:c for c in read_jsonl('data/reasoning_v1/test.jsonl')}
    table=[];scores={}
    for model in ['base','round3']:
        for enabled in ['no_feedback','feedback']:
            name=f'test_{model}_records_{enabled}';rows=read_jsonl(root/name/'predictions.jsonl')
            roots=Counter();first_feedback=Counter();correct=0;valid=0;rescued=0;consistent_wrong=0
            scores[name]={r['id']:False for r in rows}
            for r in rows:
                if r['feedback']:first_feedback[r['feedback']]+=1
                if r['final_score']['record_check_valid'] and not r['final_score']['correct']:consistent_wrong+=1
                try:
                    obj=parse_output(r['attempts'][-1]['raw'])
                    roots[str(sorted(obj)) if isinstance(obj,dict) else type(obj).__name__]+=1
                    if not isinstance(obj,dict):continue
                    if isinstance(obj.get('patch'),dict):patch=obj['patch']
                    elif {'status','capacity_updates','shipment_updates'}<=set(obj) and set(obj)<={'status','capacity_updates','shipment_updates','checks'}:
                        patch={k:obj[k] for k in ['status','capacity_updates','shipment_updates']}
                    else:continue
                    compile_patch(cases[r['id']]['initial'],patch);valid+=1
                    yes=score(cases[r['id']],json.dumps(patch))['correct'];correct+=yes
                    scores[name][r['id']]=yes
                    rescued+=yes and not r['final_score']['correct']
                except (ValueError,KeyError,TypeError):pass
            # JSON failures are counted independently to avoid reusing a previous obj.
            bad=0
            for r in rows:
                try:parse_output(r['attempts'][-1]['raw'])
                except (ValueError,TypeError):bad+=1
            roots['invalid_JSON']=bad
            table.append({'run':name,'n':len(rows),'primary_correct':sum(r['final_score']['correct'] for r in rows),
                'posthoc_patch_only_correct':correct,'posthoc_patch_valid':valid,
                'correct_patches_excluded_by_record_contract':rescued,
                'checker_consistent_but_reference_wrong':consistent_wrong,
                'final_root_schema_counts':dict(roots),'first_feedback_counts':dict(first_feedback)})
    transitions={}
    for model in ['base','round3']:
        a=scores[f'test_{model}_records_no_feedback'];b=scores[f'test_{model}_records_feedback']
        transitions[model]={'patch_only_improved':sum(not a[k] and b[k] for k in a),
                            'patch_only_regressed':sum(a[k] and not b[k] for k in a)}
    write_json(root/'tables/record_contract_diagnostics.json',{'kind':'posthoc_diagnostic_not_primary_or_new_inference',
        'rule':'Only parse complete JSON. Extract existing patch dictionary or existing root patch keys; ignore checks metadata. No brace healing, value correction, oracle selection or LLM calls.',
        'results':table,'posthoc_feedback_transitions':transitions})
    print(json.dumps({'results':table,'transitions':transitions},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
