"""Adapted OptiGuide-style generation -> execution -> feedback loop.

The official OptiGuide code is NOT silently replaced in reported comparisons:
this implementation is labeled 'adapted_structured', uses JSON patches + HiGHS,
and is not a reproduction of original OptiGuide/AutoGen/Gurobi results.
"""
import argparse
import json
import random
from pathlib import Path
from .evaluation import deployable_feedback, score, summarize
from .io import digest, read_jsonl, write_json
from .prompts import messages,system_prompt


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config", default="configs/pilot.json")
    p.add_argument("--data", default="data/pilot.jsonl")
    p.add_argument("--output", required=True)
    p.add_argument("--adapter")
    p.add_argument("--limit", type=int)
    p.add_argument("--repairs", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    args=p.parse_args()
    config=json.loads(Path(args.config).read_text(encoding="utf-8"))
    cases=read_jsonl(args.data)
    if args.limit:cases=cases[:args.limit]
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    predpath=out/"predictions.jsonl"
    existing=read_jsonl(predpath) if args.resume and predpath.exists() else []
    if predpath.exists() and not args.resume:
        raise FileExistsError("Use a new output directory, or --resume with matching metadata.")
    metadata={"model_id":config["model_id"], "revision":config["revision"],
              "quantized":config["quantized"],"adapter":args.adapter,
              "max_new_tokens":config["max_new_tokens"],"repairs":args.repairs,
              "data_sha256":digest(cases),"framework":"adapted_structured_v1",
              "prompt_version":config.get("prompt_version","v1"),
              "system_prompt":system_prompt(config.get("prompt_version","v1")),
              "seed":config["seed"]}
    metapath=out/"run.json"
    if args.resume and metapath.exists():
        old=json.loads(metapath.read_text(encoding="utf-8"))
        for key,value in metadata.items():
            if old.get(key)!=value:raise ValueError(f"Resume mismatch: {key}")
    from .model import load,generate,environment
    import torch
    random.seed(config["seed"]);torch.manual_seed(config["seed"])
    metadata["environment"]=environment()
    write_json(metapath,metadata)
    print(json.dumps(metadata),flush=True)
    model,tokenizer=load(config["model_id"],config["revision"],config["quantized"],args.adapter)
    finished={x["id"] for x in existing}
    for i,case in enumerate(cases):
        if case["id"] in finished:continue
        raw,usage=generate(model,tokenizer,messages(case,prompt_version=config.get("prompt_version","v1")),config["max_new_tokens"])
        attempts=[{"raw":raw,"usage":usage}]
        for _ in range(args.repairs):
            feedback=deployable_feedback(case["initial"],raw)
            if feedback is None:break
            raw,usage=generate(model,tokenizer,messages(case,raw,feedback,prompt_version=config.get("prompt_version","v1")),config["max_new_tokens"])
            attempts.append({"raw":raw,"usage":usage,"feedback":feedback})
        row={"id":case["id"],"attempts":attempts,
             "first_score":score(case,attempts[0]["raw"]),"final_score":score(case,raw)}
        with predpath.open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(row,ensure_ascii=False)+"\n")
        existing.append(row)
        print(f"{i+1}/{len(cases)} {case['id']} correct={row['final_score']['correct']} seconds={sum(a['usage']['seconds'] for a in attempts):.2f}",flush=True)
        write_json(out/"summary.json",{
            "completed":len(existing),"expected":len(cases),"complete":len(existing)==len(cases),
            "first_pass":summarize([x["first_score"] for x in existing]),
            "final":summarize([x["final_score"] for x in existing])})


if __name__=="__main__": main()
