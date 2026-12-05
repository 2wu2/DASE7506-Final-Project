import json

SYSTEM = '''You update a procurement planning model after a disruption notice.
Return ONLY a JSON object. Do not return Python or prose.
Schema: {"status":"apply|clarify|no_change","capacity_updates":[{"supplier":"A","week":2,"capacity":3}],"shipment_updates":[{"shipment_id":"S1","arrival_week":4}]}
Weeks are one-based. List every affected week separately. NEW-order capacity and confirmed shipments are distinct. Preserve all unaffected data. If a required numeric limit is missing, use clarify with empty arrays. For irrelevant notices use no_change with empty arrays. Use exactly the three top-level keys in the schema. Do not copy example values unless the notice requires them.'''


def system_prompt(version="v1"):
    if version == "v1":
        return SYSTEM
    if version == "v2":
        return SYSTEM + '''
Status semantics are mandatory:
- apply: the notice gives a definite change to the planning model. Use apply for a confirmed shipment delay, even if NEW-order capacity is unchanged.
- clarify: information required to determine the numeric update is missing. Both update arrays must be empty.
- no_change: no planning data change is needed. Both update arrays must be empty.
If either update array is nonempty, status MUST be apply. A shipment rescheduling is a model change, not no_change.
Before returning, check that the status agrees with the arrays and the notice. Do not discard a required update merely to satisfy the schema.'''
    raise ValueError(f"Unknown prompt version: {version}")


def messages(case, previous=None, feedback=None, prompt_version="v1"):
    # Whitelist is critical: reference labels and event facts never enter prompts.
    prompt = "Original model:\n" + json.dumps(case["initial"], separators=(",", ":")) + "\nNotice:\n" + case["notice"]
    out = [{"role":"system", "content":system_prompt(prompt_version)}, {"role":"user", "content":prompt}]
    if previous is not None:
        out += [{"role":"assistant", "content":previous}, {"role":"user", "content":"Verification feedback: " + feedback + "\nReturn the corrected JSON only."}]
    return out
