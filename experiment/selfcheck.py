"""Infrastructure/reference checks. These are explicitly NOT LLM results."""
import argparse
import json
from pathlib import Path
from .data import reference_update
from .evaluation import score,summarize
from .io import read_jsonl,write_json
from .planning import check_plan,solve


def main():
    p=argparse.ArgumentParser();p.add_argument("--data",default="data/pilot.jsonl")
    p.add_argument("--output",default="results/reference_selfcheck.json")
    args=p.parse_args()
    cases=read_jsonl(args.data); rows=[]
    for case in cases:
        rows.append(score(case,json.dumps(case["reference"])))
        model=reference_update(case)
        result=solve(model)
        assert result["success"] and check_plan(model,result["plan"])["feasible"]
    report={"type":"reference_and_infrastructure_selfcheck_not_llm_evaluation",
            "summary":summarize(rows)}
    write_json(args.output,report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
