"""Prepare actual generated-response training comparisons, never fabricate noise.

unfiltered_synthetic = unverified model outputs (may contain factual errors).
verified_synthetic = passing outputs; gold_sft = independently designed targets.
The imperfect synthetic baseline must NOT be described as clean SFT in a paper.
Groups are matched by type and task count, but filtering can alter difficulty;
that selection effect remains a stated limitation.
"""
import argparse
import random
from collections import defaultdict
from pathlib import Path
from .evaluation import parse_output,score
from .io import read_jsonl,write_json,write_jsonl
from .planning import compile_patch


def main():
    p=argparse.ArgumentParser();p.add_argument("--data",default="data/train.jsonl")
    p.add_argument("--predictions",required=True);p.add_argument("--output",default="data/training")
    p.add_argument("--per-kind",type=int,default=20);p.add_argument("--seed",type=int,default=7506)
    a=p.parse_args();rng=random.Random(a.seed)
    cases={x["id"]:x for x in read_jsonl(a.data)}
    pool=defaultdict(list); accepted=defaultdict(list)
    for pred in read_jsonl(a.predictions):
        case=cases[pred["id"]]
        if not case["family_id"].startswith("train-"):raise ValueError("Training-only predictions required")
        raw=pred["attempts"][0]["raw"]
        try:
            target=parse_output(raw)
            compile_patch(case["initial"],target)
        except (ValueError,TypeError,KeyError):continue
        row={**case,"training_target":target}
        pool[case["kind"]].append(row)
        if score(case,raw)["correct"]:accepted[case["kind"]].append(row)
    kinds=sorted({x["kind"] for x in cases.values()})
    naive=[];verified=[];gold=[];counts={}
    for k in kinds:
        n=min(a.per_kind,len(accepted[k]),len(pool[k]))
        if n==0:raise ValueError(f"No verified samples for {k}; generate more training predictions.")
        rng.shuffle(pool[k]);rng.shuffle(accepted[k])
        naive+=pool[k][:n];verified+=accepted[k][:n]
        gold += [{**x,"training_target":x["reference"]} for x in pool[k][:n]]
        counts[k]={"parseable":len(pool[k]),"accepted":len(accepted[k]),"selected":n}
    out=Path(a.output)
    for name,rows in [("unfiltered_synthetic",naive),("verified_synthetic",verified),("gold_sft",gold)]:
        write_jsonl(out/f"{name}.jsonl",rows)
    write_json(out/"selection.json",{"seed":a.seed,"counts":counts,"n_per_arm":len(gold),
        "warning":"Unfiltered synthetic targets may be wrong; include the clean gold_sft control."})


if __name__=="__main__":main()
