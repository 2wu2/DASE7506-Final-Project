"""Question-level accuracy, with paired bootstrap grouped by macro family."""
import csv
import json
from pathlib import Path
import random
from .io import read_jsonl,write_json


def main():
    root=Path('results/external_coffee_v1')
    runs={};tables=[]
    for method in ['structured','ported_optiguide_restricted']:
        for model in ['base','round3']:
            name=f'{method}_{model}';folder=root/name
            summary=json.loads((folder/'summary.json').read_text())
            if not summary['complete'] or summary['completed']!=273:raise ValueError('Incomplete external run')
            runs[name]={x['id']:x for x in read_jsonl(folder/'predictions.jsonl')}
            tables.append({'method':method,'model':model,'n':273,
                'first_answer_accuracy':summary['first']['answer_accuracy'],
                'final_answer_accuracy':summary['final']['answer_accuracy'],
                'final_executable_rate':summary['final']['executable_rate'],
                'operation_accuracy_structured_only':summary['final']['structured_operation_accuracy'],
                **{k:summary[k] for k in ['llm_calls','input_tokens','output_tokens','generation_seconds']}})
    names=list(runs)
    for name in names[1:]:assert runs[name].keys()==runs[names[0]].keys()
    pairs=[('structured_base','structured_round3'),
           ('ported_optiguide_restricted_base','ported_optiguide_restricted_round3'),
           ('ported_optiguide_restricted_base','structured_base'),
           ('ported_optiguide_restricted_round3','structured_round3')]
    comparisons=[]
    for baseline,name in pairs:
        for stage in ['first','final']:
            families={}
            for k,x in runs[baseline].items():
                y=runs[name][k]
                assert x['family_id']==y['family_id']
                families.setdefault(x['family_id'],[]).append(int(y[stage]['answer_match'])-int(x[stage]['answer_match']))
            groups=list(families.values());rng=random.Random(7506);draws=[]
            for _ in range(2000):
                selected=[groups[rng.randrange(len(groups))] for _ in groups]
                draws.append(sum(sum(g) for g in selected)/sum(len(g) for g in selected))
            draws.sort()
            comparisons.append({'baseline':baseline,'run':name,'stage':stage,
                'question_accuracy_difference':sum(sum(g) for g in groups)/273,
                'macro_family_count':len(groups),'cluster_bootstrap_ci95':[draws[50],draws[1950]],
                'warning':'Only seven public macro families; interval excludes training-seed uncertainty.'})
    out=root/'tables';out.mkdir(exist_ok=True)
    with (out/'results.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=tables[0].keys());writer.writeheader();writer.writerows(tables)
    write_json(out/'paired_comparisons.json',comparisons)
    write_json(out/'limitations.json',{'original_optiguide_reproduction':False,
        'ported_baseline':'Official writer/safeguard/debug prompts, local model driver, restricted Python expressions and HiGHS; no AutoGen and no interpretation stage.',
        'metric':'Published numerical objective/status match, not full semantic model equivalence.',
        'sample_dependence':'273 question variants from seven macro families, not 273 independent applications.',
        'training':'External material used only for evaluation.'})
    print(json.dumps(tables,indent=2))


if __name__=='__main__':main()
