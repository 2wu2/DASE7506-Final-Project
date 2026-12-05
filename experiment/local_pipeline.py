"""Continue the bounded local startup experiment after verified weights arrive.

This job runs the 30-case pilot, 24-case development diagnostics and a TWO-STEP
training compatibility check. It does not pretend to complete the final paper
or the full training comparison. Every step logs a command and exit code.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .io import write_json


def main():
    p=argparse.ArgumentParser();p.add_argument("--model-path",required=True)
    p.add_argument("--wait-minutes",type=int,default=120)
    a=p.parse_args();model_path=Path(a.model_path)
    root=Path(__file__).resolve().parents[1]
    output=root/"results"/"local_startup";output.mkdir(parents=True,exist_ok=True)
    state={"stage":"waiting_for_verified_weights","pid":os.getpid(),"steps":[],
           "started_utc":datetime.now(timezone.utc).isoformat(),
           "purpose":"startup_pilot_and_training_compatibility_not_final_results"}
    def save():
        state["updated_utc"]=datetime.now(timezone.utc).isoformat()
        write_json(output/"status.json",state)
    save();start=time.monotonic()
    while not (model_path/"verified_download.json").exists():
        if time.monotonic()-start>a.wait_minutes*60:
            state["stage"]="blocked_weight_download";save();return 2
        state["downloaded_bytes"]=sum(x.stat().st_size for x in model_path.glob("*.safetensors*"))
        save();time.sleep(10)
    env=os.environ.copy();env["EXPERIMENT_MODEL_PATH"]=str(model_path)
    env["HF_HUB_OFFLINE"]="1";env["TRANSFORMERS_OFFLINE"]="1"
    env["PYTHONUTF8"]="1";env["TOKENIZERS_PARALLELISM"]="false"
    commands=[
        ("pilot",["-m","experiment.run","--data","data/pilot.jsonl","--output","results/qwen7b_pilot","--repairs","1","--resume"]),
        ("development_challenge",["-m","experiment.run","--data","data/development_challenge.jsonl","--output","results/qwen7b_challenge","--repairs","1","--resume"]),
        ("training_smoke",["-m","experiment.train","--data","data/train.jsonl","--output","checkpoints/smoke7b","--limit","24","--max-steps","2"]),
        ("pilot_tables",["-m","experiment.report","--runs","results/rule_pilot","results/qwen7b_pilot","--output","results/pilot_tables"]),
    ]
    for name,cmd in commands:
        state["stage"]=name;save()
        logfile=output/f"{name}.log"
        print(f"Starting {name}",flush=True)
        t=time.perf_counter()
        with logfile.open("w",encoding="utf-8") as log:
            process=subprocess.run([sys.executable,"-u",*cmd],cwd=root,env=env,
                stdout=log,stderr=subprocess.STDOUT)
        state["steps"].append({"name":name,"command":[sys.executable,*cmd],"exit_code":process.returncode,
                              "seconds":time.perf_counter()-t,"log":str(logfile.relative_to(root))})
        save()
        if process.returncode:
            state["stage"]="failed_"+name;save();return process.returncode
    state["stage"]="completed_startup_experiment";save()
    print(json.dumps(state,indent=2),flush=True)
    return 0


if __name__=="__main__":raise SystemExit(main())
