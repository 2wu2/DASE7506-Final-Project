"""Report the fresh cloud v2 matrix separately from original/replay evidence."""
import csv
import json
from pathlib import Path
import random
from .io import read_jsonl,write_json


def generate(root):
    root=Path(root);table=[];runs={};data_hashes=set()
    for method in ['structured','ported_optiguide_restricted']:
        for model in ['base','round3']:
            name=f'{method}_{model}';folder=root/name
            summary=json.loads((folder/'summary.json').read_text())
            assert summary['complete'] and summary['completed']==273
            data_hashes.add(json.loads((folder/'run.json').read_text())['questions_sha256'])
            runs[name]={x['id']:x for x in read_jsonl(folder/'predictions.jsonl')}
            table.append({'method':method,'model':model,'n':273,
                'first_correct':round(summary['first']['answer_accuracy']*273),
                'final_correct':round(summary['final']['answer_accuracy']*273),
                'first_answer_accuracy':summary['first']['answer_accuracy'],
                'final_answer_accuracy':summary['final']['answer_accuracy'],
                'first_executable_rate':summary['first']['executable_rate'],
                'final_executable_rate':summary['final']['executable_rate'],
                'first_operation_accuracy_structured_only':summary['first']['structured_operation_accuracy'],
                'final_operation_accuracy_structured_only':summary['final']['structured_operation_accuracy'],
                **{k:summary[k] for k in ['llm_calls','input_tokens','output_tokens','generation_seconds']}})
    assert len(data_hashes)==1
    pairs=[('structured_base','structured_round3'),('ported_optiguide_restricted_base','ported_optiguide_restricted_round3'),
           ('ported_optiguide_restricted_base','structured_base'),('ported_optiguide_restricted_round3','structured_round3')]
    comparisons=[]
    for baseline,name in pairs:
        assert runs[baseline].keys()==runs[name].keys()
        for stage in ['first','final']:
            families={}
            for key,x in runs[baseline].items():
                y=runs[name][key];assert x['family_id']==y['family_id']
                families.setdefault(x['family_id'],[]).append(int(y[stage]['answer_match'])-int(x[stage]['answer_match']))
            groups=list(families.values());rng=random.Random(7506);draws=[]
            for _ in range(2000):
                chosen=[groups[rng.randrange(len(groups))] for _ in groups]
                draws.append(sum(sum(g) for g in chosen)/sum(len(g) for g in chosen))
            draws.sort();comparisons.append({'baseline':baseline,'run':name,'stage':stage,
                'question_accuracy_difference':sum(sum(g) for g in groups)/273,
                'macro_families':len(groups),'cluster_ci95':[draws[50],draws[1950]],
                'warning':'Only seven macro clusters; single training seed; post-audit exploratory evaluation.'})
    out=root/'tables';out.mkdir(exist_ok=True)
    with (out/'results.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    write_json(out/'paired_comparisons.json',comparisons)
    write_json(out/'limitations.json',{'native_optiguide_reproduction':False,
        'scope':'Post-audit fresh cloud interactions; external questions already inspected. Not a new blind test.',
        'executor':'Restricted port; same safeguard and one error-feedback repair, HiGHS; no AutoGen or interpretation stage.',
        'comparability':'Use within-cloud v2 contrasts. Hardware, torch version, prompt contract and interface differ from local v1.',
        'semantic_metric':'Objective agreement is not full semantic equivalence; operation match reported for structured interface only.'})
    return table


if __name__=='__main__':print(json.dumps(generate('results/external_coffee_v2_cloud'),indent=2))
