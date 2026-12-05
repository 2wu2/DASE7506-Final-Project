"""Rebuild tables from raw outputs, with paired bootstrap intervals.

Bootstrap unit is the independent family, not a reformulation of one case.
The v1 dataset currently has one task per family. This also supports future
datasets containing multiple paraphrases per family.
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from .io import read_jsonl,write_json
from .evaluation import summarize


def interval(values, seed=7506, repetitions=2000):
    if not values:return [None,None]
    rng=random.Random(seed);n=len(values)
    draws=sorted(sum(values[rng.randrange(n)] for _ in range(n))/n for _ in range(repetitions))
    return [draws[int(.025*repetitions)],draws[int(.975*repetitions)]]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs",nargs="+",required=True)
    p.add_argument("--output",default="results/tables")
    a=p.parse_args();table=[];paired={};metadata={}
    for folder in a.runs:
        folder=Path(folder)
        rows=read_jsonl(folder/"predictions.jsonl")
        meta=json.loads((folder/"run.json").read_text(encoding="utf-8"))
        summary=json.loads((folder/"summary.json").read_text(encoding="utf-8"))
        if not summary["complete"]:raise ValueError(f"Incomplete run: {folder}")
        metadata[str(folder)]=meta
        for stage in ["first_score","final_score"]:
            scores=[x[stage] for x in rows];by_family=defaultdict(list)
            for x in scores:by_family[x["family_id"]].append(float(x["correct"]))
            means={k:sum(v)/len(v) for k,v in by_family.items()}
            ci=interval(list(means.values()))
            timing=sum(at["usage"]["seconds"] for x in rows for at in (x["attempts"][:1] if stage=="first_score" else x["attempts"]))
            table.append({"run":str(folder),"stage":stage,**{k:v for k,v in summarize(scores).items() if k!="by_kind"},
                          "family_accuracy_ci_low":ci[0],"family_accuracy_ci_high":ci[1],
                          "total_generation_seconds":timing})
            paired[(str(folder),stage)]=means
    comparisons=[]
    if len(a.runs)>1:
        baseline=str(Path(a.runs[0]))
        for name in a.runs[1:]:
            name=str(Path(name))
            for stage in ["first_score","final_score"]:
                if metadata[baseline]["data_sha256"]!=metadata[name]["data_sha256"]:
                    raise ValueError("Paired comparisons require exactly the same data.")
                x,y=paired[(baseline,stage)],paired[(name,stage)]
                if x.keys()!=y.keys():raise ValueError("Mismatched families")
                differences=[y[k]-x[k] for k in sorted(x)]
                comparisons.append({"baseline":baseline,"run":name,"stage":stage,
                    "mean_paired_accuracy_difference":sum(differences)/len(differences),
                    "ci95":interval(differences)})
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    with (out/"main_results.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    write_json(out/"paired_comparisons.json",comparisons)
    write_json(out/"provenance.json",metadata)
    print(json.dumps(table,indent=2))


if __name__=="__main__":main()
