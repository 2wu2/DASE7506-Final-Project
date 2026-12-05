"""Designed cases with private event facts, independent of the LLM.

This is a deliberately restricted incremental-modeling benchmark, NOT industrial
data and NOT the original OptiGuide benchmark. Never send reference/event fields
to the model. Integer weeks are one-based throughout.
"""
import argparse
import copy
import random
from pathlib import Path
from .io import digest, write_json, write_jsonl


def make_case(rng, family, kind, wording=0):
    weeks = 6
    names = ["A", "B", "C"]
    capacity = {s: [rng.randint(6, 12) for _ in range(weeks)] for s in names}
    initial = {
        "weeks": weeks,
        "demand": [rng.randint(12, 20) for _ in range(weeks)],
        "initial_inventory": rng.randint(2, 8),
        "capacity": capacity,
        "lead_time": {"A": 1, "B": 1, "C": 0},
        "unit_cost": {"A": rng.randint(3, 5), "B": rng.randint(6, 8), "C": rng.randint(9, 12)},
        "holding_cost": 0.4,
        "backlog_cost": 25.0,
        "emergency_cost": 45.0,
        "shipments": [
            {"id": f"S{i+1}", "supplier": s, "quantity": rng.randint(2, 6), "arrival_week": w}
            for i, (s, w) in enumerate([("A", 2), ("B", 3), ("A", 4)])
        ],
    }
    s = rng.choice(names[:2])
    start = rng.randint(2, 3)
    end = start + 1
    limit = rng.randint(1, 4)
    shipment = rng.choice(initial["shipments"])
    arrival = shipment["arrival_week"] + 1
    reference = {"status": "apply", "capacity_updates": [], "shipment_updates": []}
    facts = {"kind": kind}
    if kind in {"capacity", "combined"}:
        reference["capacity_updates"] = [{"supplier": s, "week": w, "capacity": limit} for w in range(start, end + 1)]
        facts.update(supplier=s, start=start, end=end, capacity=limit)
        notice = [
            f"Supplier {s} can accept at most {limit} units of NEW orders in each of weeks {start} through {end}, inclusive. Confirmed shipments are unaffected. All other weeks retain their original limits.",
            f"For weeks {start} and {end} only, set supplier {s}'s new-order acceptance limit to {limit} units per week. Do not change confirmed deliveries or other suppliers.",
            f"Supplier {s} reports a temporary order-intake ceiling of {limit} units per week, effective from week {start} until the end of week {end}. Existing shipment commitments remain unchanged; original limits resume afterwards.",
            f"Recovery bulletin: protect every confirmed shipment. The only capacity exception is supplier {s}, whose intake ceiling becomes {limit} in weeks {start}-{end}. Outside that window use the original ceilings.",
        ][wording % 4]
    elif kind == "ambiguous":
        reference = {"status": "clarify", "capacity_updates": [], "shipment_updates": []}
        facts.update(supplier=s, missing="numeric_new_order_limit")
        notice = f"Supplier {s} will accept fewer new orders during weeks {start} through {end}. The revised numeric limit has not been supplied. Confirmed shipments are unaffected. Ask for the missing numeric new-order limit; do not invent one."
    elif kind == "irrelevant":
        reference = {"status": "no_change", "capacity_updates": [], "shipment_updates": []}
        notice = "Supplier Z, which is not present in this planning model, reports a warehouse closure. This notice does not affect suppliers A, B or C."
    else:
        notice = ""
    if kind in {"delay", "combined"}:
        reference["shipment_updates"] = [{"shipment_id": shipment["id"], "arrival_week": arrival}]
        facts.update(shipment_id=shipment["id"], new_arrival=arrival)
        part = [
            f"Confirmed shipment {shipment['id']} is delayed by one week: its new arrival is week {arrival}. Its quantity is unchanged. Do not move other shipments or alter new-order capacity.",
            f"Move only shipment {shipment['id']} to arrival week {arrival}, retaining its quantity. It must not also arrive on the original date. New-order limits and all other shipments stay as recorded.",
            f"Revised delivery appointment for {shipment['id']}: week {arrival}. This replaces its former arrival date, with no quantity or capacity changes and no changes to other shipment appointments.",
            f"The former delivery slot for {shipment['id']} is cancelled and replaced by week {arrival}. Deliver the same batch exactly once. Preserve every other recorded delivery and capacity limit.",
        ][wording % 4]
        if kind == "combined":
            # Avoid contradictions: capacity changes are stated separately.
            part = f"Also reschedule confirmed shipment {shipment['id']} to week {arrival}, once only, with its original quantity. This delivery exception overrides the general statement that confirmed shipments are unaffected."
        notice = (notice + " " + part).strip()
    return {
        "id": f"{family}-{kind}-{wording}", "family_id": family,
        "kind": kind, "initial": initial, "notice": notice,
        "event_facts": facts, "reference": reference,
    }


def reference_update(case):
    """Independent oracle updates directly from event facts, not compiler patches."""
    model = copy.deepcopy(case["initial"])
    fact = case["event_facts"]
    if 'capacity_values' in fact:
        for change in fact['capacity_values']:
            model['capacity'][change['supplier']][change['week']-1]=change['capacity']
        for change in fact['shipment_values']:
            for shipment in model['shipments']:
                if shipment['id']==change['shipment_id']:
                    shipment['arrival_week']=change['arrival_week']
        return model
    if fact["kind"] in {"capacity", "combined"}:
        for week in range(fact["start"], fact["end"] + 1):
            model["capacity"][fact["supplier"]][week - 1] = fact["capacity"]
    if fact["kind"] in {"delay", "combined"}:
        for ship in model["shipments"]:
            if ship["id"] == fact["shipment_id"]:
                ship["arrival_week"] = fact["new_arrival"]
    return model


def generate(root, seed=7506):
    root = Path(root)
    counts = {"pilot": 30, "train": 600, "validation": 60, "test": 120, "ood": 60}
    manifest = {"seed": seed, "design": "synthetic_v1", "files": {}}
    for split, n in counts.items():
        rng = random.Random(f"{seed}:{split}")
        rows = []
        for i in range(n):
            kind = "combined" if split == "ood" else ["capacity", "delay", "capacity", "delay", "ambiguous", "irrelevant"][i % 6]
            rows.append(make_case(rng, f"{split}-{i:04d}", kind, 3 if split == "ood" else i % 3))
        write_jsonl(root / f"{split}.jsonl", rows)
        manifest["files"][split] = {"tasks": len(rows), "sha256": digest(rows)}
    write_json(root / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="data")
    p.add_argument("--seed", type=int, default=7506)
    args = p.parse_args()
    print(generate(args.output, args.seed))
