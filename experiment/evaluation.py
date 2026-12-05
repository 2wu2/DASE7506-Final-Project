import json
import re
from .data import reference_update
from .planning import PatchError, check_plan, compile_patch, solve


def parse_output(raw):
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    # No arbitrary extraction or execution: extra prose is a format failure.
    return json.loads(text)


def normalized(patch):
    return {"status":patch["status"],
            "capacity_updates":sorted(patch["capacity_updates"], key=lambda x:(x["supplier"],x["week"])),
            "shipment_updates":sorted(patch["shipment_updates"], key=lambda x:x["shipment_id"])}


def deployable_feedback(initial, raw):
    """Uses only input/schema, never the hidden reference or event_facts.

This first version checks structure and target validity, not full semantic
faithfulness to the notice. Semantic metrics require independent references.
"""
    try:
        patch = parse_output(raw)
        compile_patch(initial, patch)
        return None
    except (ValueError, TypeError, KeyError) as exc:
        return f"{type(exc).__name__}: {exc}"


def score(case, raw):
    row = {"id":case["id"], "family_id":case["family_id"], "kind":case["kind"],
           "format_valid":False, "correct":False, "status_correct":False,
           "reference_plan_feasible":None, "relative_cost_gap":None, "error":None}
    try:
        patch = parse_output(raw)
        updated = compile_patch(case["initial"], patch)
        row["format_valid"] = True
        row["status_correct"] = patch["status"] == case["reference"]["status"]
        row["correct"] = normalized(patch) == normalized(case["reference"])
        if case["reference"]["status"] == "apply":
            if patch["status"] != "apply":
                row["reference_plan_feasible"] = False
                return row
            solution = solve(updated)
            if solution["success"]:
                expected = reference_update(case)
                feasible = check_plan(expected, solution["plan"])["feasible"]
                row["reference_plan_feasible"] = feasible
                # Both objective functions share protected coefficients.
                if feasible:
                    optimum = solve(expected)
                    row["relative_cost_gap"] = (solution["objective"]-optimum["objective"])/max(abs(optimum["objective"]),1e-9)
    except (ValueError, TypeError, KeyError) as exc:
        row["error"] = str(exc)
        if case["reference"]["status"] == "apply":
            row["reference_plan_feasible"] = False
    return row


def summarize(rows):
    n=len(rows)
    if not n:
        return {"n":0}
    plans=[x["reference_plan_feasible"] for x in rows if x["reference_plan_feasible"] is not None]
    gaps=[x["relative_cost_gap"] for x in rows if x["relative_cost_gap"] is not None]
    return {"n":n, "update_accuracy":sum(x["correct"] for x in rows)/n,
            "format_valid_rate":sum(x["format_valid"] for x in rows)/n,
            "status_accuracy":sum(x["status_correct"] for x in rows)/n,
            "reference_plan_feasible_rate":sum(plans)/len(plans) if plans else None,
            "plan_metric_n":len(plans), "conditional_mean_relative_cost_gap":sum(gaps)/len(gaps) if gaps else None,
            "cost_gap_n":len(gaps),
            "by_kind":{k:{"n":sum(x["kind"]==k for x in rows),"accuracy":sum(x["correct"] for x in rows if x["kind"]==k)/sum(x["kind"]==k for x in rows)} for k in sorted({x["kind"] for x in rows})}}
