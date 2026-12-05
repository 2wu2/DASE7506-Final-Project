"""LP planning solved by open-source HiGHS through SciPy; no solver license.

Capacity constrains NEW order intake, not physical output or confirmed shipments.
Backlog is allowed, emergency purchases arrive immediately, future arrivals are
represented through their exact week. Inventory balance is physically enforced.
"""
import copy
import math
import numpy as np
from scipy.optimize import linprog


class PatchError(ValueError):
    pass


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def compile_patch(initial, patch):
    if not isinstance(patch, dict):
        raise PatchError("Output must be a JSON object.")
    required = {"status", "capacity_updates", "shipment_updates"}
    if set(patch) != required:
        raise PatchError("Use exactly status, capacity_updates, shipment_updates.")
    if patch["status"] not in {"apply", "clarify", "no_change"}:
        raise PatchError("Unknown status.")
    for key in ["capacity_updates", "shipment_updates"]:
        if not isinstance(patch[key], list):
            raise PatchError(f"{key} must be an array.")
    if patch["status"] != "apply" and (patch["capacity_updates"] or patch["shipment_updates"]):
        raise PatchError("clarify/no_change must not change the model.")
    out = copy.deepcopy(initial)
    seen = set()
    for change in patch["capacity_updates"]:
        if not isinstance(change, dict) or set(change) != {"supplier", "week", "capacity"}:
            raise PatchError("Each capacity update needs supplier, week, capacity.")
        s, w, cap = change["supplier"], change["week"], change["capacity"]
        if s not in out["capacity"] or not _integer(w) or not 1 <= w <= initial["weeks"]:
            raise PatchError("Invalid supplier or week.")
        if not _integer(cap) or cap < 0:
            raise PatchError("Capacity must be a nonnegative integer.")
        key = (s, w)
        if key in seen:
            raise PatchError("Duplicate capacity target.")
        seen.add(key)
        out["capacity"][s][w - 1] = cap
    seen = set()
    for change in patch["shipment_updates"]:
        if not isinstance(change, dict) or set(change) != {"shipment_id", "arrival_week"}:
            raise PatchError("Shipment updates need shipment_id and arrival_week.")
        sid, w = change["shipment_id"], change["arrival_week"]
        if not _integer(w) or not 1 <= w <= initial["weeks"]:
            raise PatchError("Invalid arrival week.")
        target = next((x for x in out["shipments"] if x["id"] == sid), None)
        if target is None or sid in seen:
            raise PatchError("Unknown or repeated shipment.")
        seen.add(sid)
        target["arrival_week"] = w
    return out


def solve(model):
    T = model["weeks"]
    suppliers = list(model["capacity"])
    # q[s,t], inventory[t], backlog[t], emergency[t]
    nq = len(suppliers) * T
    n = nq + 3 * T
    c = np.zeros(n)
    bounds = []
    for si, s in enumerate(suppliers):
        for t in range(T):
            c[si*T+t] = model["unit_cost"][s]
            # Prevent spending on new orders arriving after the planning horizon.
            upper = model["capacity"][s][t] if t + model["lead_time"][s] < T else 0
            bounds.append((0, upper))
    c[nq:nq+T] = model["holding_cost"]
    c[nq+T:nq+2*T] = model["backlog_cost"]
    c[nq+2*T:] = model["emergency_cost"]
    bounds.extend([(0, None)] * (3*T))
    # Enforce terminal backlog zero; all demand is eventually met inside horizon.
    bounds[nq+2*T-1] = (0, 0)
    eq = np.zeros((T, n)); rhs = np.zeros(T)
    for t in range(T):
        eq[t,nq+t] = 1
        eq[t,nq+T+t] = -1
        if t:
            eq[t,nq+t-1] = -1
            eq[t,nq+T+t-1] = 1
        for si,s in enumerate(suppliers):
            order_week = t - model["lead_time"][s]
            if order_week >= 0:
                eq[t,si*T+order_week] = -1
        eq[t,nq+2*T+t] = -1
        arrived = sum(x["quantity"] for x in model["shipments"] if x["arrival_week"] == t+1)
        rhs[t] = arrived - model["demand"][t] + (model["initial_inventory"] if t == 0 else 0)
    result = linprog(c, A_eq=eq, b_eq=rhs, bounds=bounds, method="highs")
    if not result.success:
        return {"success": False, "message": result.message}
    v = result.x
    return {"success": True, "objective": float(result.fun), "plan": {
        "orders": {s: v[si*T:(si+1)*T].tolist() for si,s in enumerate(suppliers)},
        "inventory": v[nq:nq+T].tolist(), "backlog": v[nq+T:nq+2*T].tolist(),
        "emergency": v[nq+2*T:].tolist(),
    }}


def check_plan(model, plan, tolerance=1e-5):
    """Independent trajectory replay, not the LP's own success flag."""
    errors = []
    net = model["initial_inventory"]
    try:
        for t in range(model["weeks"]):
            arrivals = sum(x["quantity"] for x in model["shipments"] if x["arrival_week"] == t+1)
            for s in model["capacity"]:
                q = plan["orders"][s][t]
                if not math.isfinite(q) or q < -tolerance or q > model["capacity"][s][t] + tolerance:
                    errors.append(f"capacity:{s}:{t+1}")
                order_t = t - model["lead_time"][s]
                if order_t >= 0:
                    arrivals += plan["orders"][s][order_t]
            e, inv, back = [plan[k][t] for k in ["emergency", "inventory", "backlog"]]
            if any(not math.isfinite(v) or v < -tolerance for v in [e,inv,back]):
                errors.append(f"nonnegative:{t+1}")
            net += arrivals + e - model["demand"][t]
            if abs(net - (inv-back)) > tolerance:
                errors.append(f"balance:{t+1}")
        if plan["backlog"][-1] > tolerance:
            errors.append("terminal_backlog")
    except (KeyError,TypeError,IndexError):
        errors.append("malformed_plan")
    return {"feasible": not errors, "violations": errors}
