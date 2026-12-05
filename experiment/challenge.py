"""Explicitly developmental hard cases; NOT a frozen final test set.

These authored variants use arithmetic, contrast and relative timing. They are
created after seeing the easy rule baseline, so cannot be called untouched test.
"""
import random
from .data import make_case
from .io import write_jsonl


def main():
    rng=random.Random(750609)
    rows=[]
    for i in range(24):
        kind=["capacity","delay","combined","capacity","delay","irrelevant"][i%6]
        c=make_case(rng,f"development-challenge-{i:03d}",kind,0)
        f=c["event_facts"]
        if kind=="capacity":
            supplier=f["supplier"];start=f["start"];end=f["end"];limit=f["capacity"]
            for w in range(start,end+1):c["initial"]["capacity"][supplier][w-1]=2*limit
            if i%6==0:
                c["notice"]=f"Supplier {supplier}: halve the NEW-order acceptance capacity for weeks {start} and {end}. The original limit for both weeks is recorded in the model. Do not halve quantities already committed to shipments. Return to the original schedule immediately after the affected window."
            else:
                c["notice"]=f"Please reduce supplier {supplier}'s new-order ceiling BY {limit} units per week (not TO {2*limit} units) during weeks {start} through {end}. Every confirmed shipment remains due as recorded, and the cap change expires after week {end}."
        elif kind=="delay":
            sid=f["shipment_id"];old=f["new_arrival"]-1
            other=next(s["id"] for s in c["initial"]["shipments"] if s["id"]!=sid)
            if i%6==1:
                c["notice"]=f"Do NOT move {other}. Only the batch {sid} will arrive one week later than its currently recorded week. Keep its unit count fixed and deliver it only once. This does not change the order-intake limits."
            else:
                c["notice"]=f"The old appointment for {sid}, week {old}, no longer applies. The same batch is now due in the immediately following week. Ignore a draft referring to {other}: that batch remains on its original schedule. No capacity or quantity changes."
        elif kind=="combined":
            s=f["supplier"];start=f["start"];end=f["end"];cap=f["capacity"];sid=f["shipment_id"]
            c["notice"]=f"Two separate amendments apply. First, cap NEW orders to {s} at {cap} units in each week from {start} to {end}, inclusive. Second, push {sid}'s recorded delivery out by one week. Do not reduce confirmed shipment quantities. All delivery dates except {sid} and all other order limits remain unchanged."
        else:
            c["notice"]="Supplier A has changed its account manager. Production, new-order acceptance limits, shipment quantities and delivery dates are explicitly unchanged. No amendment to the planning model is needed."
        rows.append(c)
    write_jsonl("data/development_challenge.jsonl",rows)
    print(f"Wrote {len(rows)} developmental challenge tasks; not a held-out final test.")


if __name__=="__main__":main()
