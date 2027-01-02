"""Parameter access and arithmetic contracts of the entire lifetime.

Record zero duration without inventing elapsed time.
"""

import math

from independent import need


def touched(state, method, mode, assignments, phase):
    if not state:
        return dict(total=0, active=0, token=0, dispatch=0)
    keys = set(state)
    if method == "ipom":
        if mode == "common" or phase == "support":
            keys.remove("gain")
    elif method == "mono" and mode == "own" and phase == "query":
        keys = {k for k in keys if k.startswith("direct")}
    else:
        if mode == "common" or phase == "support":
            keys = {k for k in keys if not k.startswith("direct")}
        if mode != "common":
            keys = {k for k in keys if not k.startswith("features")}
    total = sum(t.numel() for t in state.values())
    token = sum(state[k].numel() for k in keys)
    touched = set(keys)
    if method.startswith("moe_"):
        need(len(assignments) >= 2 and not len(assignments) % 2, "two levels per unit")
        for i in range(2):
            for j in range(4):
                parameters = {k for k in keys if k.startswith(f"l{i}e{j}")}
                need(len(parameters) == 4, "expert pair")
                if j < 2:
                    token -= sum(state[k].numel() for k in parameters)
                if not any(t[j] > 0 for t in assignments[i::2]):
                    touched -= parameters
    return dict(
        total=total,
        active=sum(state[k].numel() for k in touched),
        token=token,
        dispatch=sum(map(sum, assignments)),
    )


def products(c, kind, mode, copies):
    # Per law, once for its eight observations. Reads are separately per program step per prompt.
    if kind in ("mean", "near", "empty"):
        return 0, 0
    if kind == "formula":
        return 8 * 48, 12
    w = c["widths"][c["methods"].index(kind)]
    if kind == "ipom":
        core = 17 * w * w + 10 * w
        if mode != "common":
            return 8 * (core + 12), core + 12
    elif kind == "mono":
        core = 7 * w + 14 * w * w
        if mode != "common":
            return 8 * core, 16 * w // copies + 8
    elif kind == "ssm":
        core = 7 * w + 18 * w * w
    elif kind == "transformer":
        core = 7 * w + 16 * w * w
    else:
        h = 10 if kind == "moe_total" else 18
        core = 7 * w + 2 * (4 * w * w + 4 * w + 4 * w * h)
    attention = kind == "transformer" or kind.startswith("moe_")
    if mode == "common":
        hidden = core + (0 if kind == "ipom" else 6 * w) + (4 * w if attention else 0)
        return 8 * (hidden + 48), hidden + 12
    return 8 * core + (4 * 8 * 8 * w if attention else 0), core + w * 2 + (
        4 * 9 * w if attention else 0
    )


def charges(role, item, packet, state, record, tag, batch, c, d, error):
    i, kind, mode = tag
    per = d["pairs"]
    acq, read = products(c, kind, mode, per)
    compute = record["lessons"]
    rows = compute["items"]
    arms = record["answers"]
    elapsed = item["elapsed"]
    runtime = item["memory"]
    setup = item["restore"] + item["front"] + item["encode"]
    need(
        all(math.isfinite(t) and t > 0 for t in (elapsed, item["front"], item["encode"]))
        and math.isfinite(item["restore"])
        and item["restore"] >= 0
        and all(0 < k["arith"] <= k["bound"] for k in rows)
        and all(0 < sub["arith"] < sub["elapsed"] for sub in arms.values())
        and 0 < min(runtime.values()) <= max(runtime.values()) < 5 * (1 << 30),
        "actual timing observations",
    )
    fit = sum(k["bound"] for k in rows)
    asks = sum(line["elapsed"] for line in arms.values())
    need(0 < fit + asks + setup < elapsed, "service time")
    mem = packet["memory"]
    state_size = sum(k["state"].numel() * 8 for k in mem.values())
    wire = item["size"]
    calls = sum(len(k["trace"]) for k in arms.values())
    query = [q for line in arms.values() for q in line["uses"]]
    measure = touched(state, kind, mode, query, "query")
    acquisition = touched(state, kind, mode, compute["uses"], "support") if rows else None
    work = dict(
        seed=i,
        method=kind,
        mode=mode,
        phase=role,
        worlds=batch,
        examples=per,
        taught=len(rows),
        calls=calls,
        items=calls * batch * per,
        raw_state=state_size,
        bundle=wire,
        fields=len(mem),
        bytes_each=state_size // (batch * len(mem)),
        work_B=runtime["held"],
        peak_B=runtime["peak"],
        private_B=runtime["private"],
        parameters=measure["total"],
        model_B=measure["total"] * 8,
        used=measure["active"],
        per_query=measure["token"],
        activated=acquisition["active"] if rows else 0,
        per_observation=acquisition["token"] if rows else 0,
        assignments=measure["dispatch"],
        lesson_assignments=acquisition["dispatch"] if rows else 0,
        init=item["front"],
        restore=item["restore"],
        encode=item["encode"],
        update=fit,
        update_core=sum(k["arith"] for k in rows),
        program=asks,
        core=sum(k["arith"] for k in arms.values()),
        elapsed=elapsed,
        mac_lesson=acq,
        mac_read=read,
        mac_total=batch * (len(rows) * acq + read * calls * per),
        reference_error=error,
    )
    return work
