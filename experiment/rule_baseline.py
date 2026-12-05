"""Strong transparent regex baseline using public input only.

Generated notices have limited templates. A simple rule baseline is necessary to
check whether the task is too easy to justify a learned method. Its results are
not an LLM result, even if it achieves perfect synthetic accuracy.
"""
import argparse
import inspect
import json
import re
import time
from pathlib import Path
from .evaluation import score,summarize
from .io import digest,read_jsonl,write_json,write_jsonl


def predict(case):
    text=case["notice"]
    patch={"status":"apply","capacity_updates":[],"shipment_updates":[]}
    if "not present in this planning model" in text:
        patch["status"]="no_change";return patch
    if "revised numeric limit has not been supplied" in text:
        patch["status"]="clarify";return patch
    supplier=re.search(r"[Ss]upplier ([ABC])",text)
    limits=[r"at most (\d+) units",r"limit to (\d+) units",r"ceiling of (\d+) units",r"ceiling becomes (\d+)"]
    amount=next((m for pat in limits if (m:=re.search(pat,text))),None)
    ranges=[r"weeks (\d+) through (\d+)",r"weeks (\d+) and (\d+)",r"week (\d+) until the end of week (\d+)",r"weeks (\d+)-(\d+)"]
    window=next((m for pat in ranges if (m:=re.search(pat,text))),None)
    if supplier and amount and window:
        patch["capacity_updates"]=[{"supplier":supplier[1],"week":w,"capacity":int(amount[1])} for w in range(int(window[1]),int(window[2])+1)]
    shipment=re.search(r"\b(S\d+)\b",text)
    arrival=next((m for pat in [r"new arrival is week (\d+)",r"arrival week (\d+)",r"appointment for S\d+: week (\d+)",r"replaced by week (\d+)",r"reschedule confirmed shipment S\d+ to week (\d+)"] if (m:=re.search(pat,text))),None)
    if shipment and arrival:
        patch["shipment_updates"]=[{"shipment_id":shipment[1],"arrival_week":int(arrival[1])}]
    if not patch["capacity_updates"] and not patch["shipment_updates"]:patch["status"]="clarify"
    return patch


def main():
    p=argparse.ArgumentParser();p.add_argument("--data",default="data/pilot.jsonl")
    p.add_argument("--output",default="results/rule_pilot");a=p.parse_args()
    cases=read_jsonl(a.data);rows=[]
    for case in cases:
        start=time.perf_counter();raw=json.dumps(predict(case))
        usage={"seconds":time.perf_counter()-start,"input_tokens":0,"output_tokens":0}
        result=score(case,raw)
        rows.append({"id":case["id"],"attempts":[{"raw":raw,"usage":usage}],"first_score":result,"final_score":result})
    out=Path(a.output)
    write_jsonl(out/"predictions.jsonl",rows)
    write_json(out/"run.json",{"model_id":"deterministic_regex_not_llm","revision":digest(inspect.getsource(predict)),"data_sha256":digest(cases),"framework":"rule_baseline"})
    summary=summarize([x["first_score"] for x in rows])
    write_json(out/"summary.json",{"completed":len(rows),"expected":len(cases),"complete":True,"first_pass":summary,"final":summary})
    print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
