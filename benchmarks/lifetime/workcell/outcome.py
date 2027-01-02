"""Score full histories and paired alternatives. No training dependency."""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import numpy as np

LIMITS = {
    "short": 0.004,
    "hidden": 0.008,
    "shuffle": 0.008,
    "other": 0.002,
    "cut": 0.02,
    "reason": 0.02,
    "request": 0.02,
    "reverse": 0.02,
    "stale": 0.02,
    "hold": 0.03,
    "nearest": 0.03,
}


def read(p):
    return json.loads(p.read_bytes())


def upper(k, p):
    return math.fsum(math.comb(32, i) * p**i * (1.0 - p) ** (32 - i) for i in range(k, 33))


def lower(k):
    if k < 1:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if upper(k, mid) < 0.05:
            lo = mid
        else:
            hi = mid
    return lo


def gains(replay):
    tasks = replay["scenes"][2:]
    assert [x["key"] for x in tasks] == ["interrupt", "novel", "later"]
    assert len(replay["lessons"]) == 4
    out = {}
    for k in LIMITS:
        if k in {"hold", "nearest"}:
            seq = [x[k] - x["learnt"] for x in replay["lessons"]]
        elif k == "hidden":
            seq = [x["unknown"] - x["methods"]["real"]["cost"] for x in tasks]
        else:
            field = "cost" if k in {"short", "shuffle", "other"} else "error"
            seq = [x["methods"][k][field] - x["methods"]["real"][field] for x in tasks]
        out[k] = math.fsum(seq) / len(seq)
    return out


def episode(aged, row, sim):
    assert aged["name"] == row["name"] == sim["name"]
    assert (row["model"], row["domain"], row["owner"]) == (sim["model"], sim["domain"], sim["twin"])
    assert row["generation"] == 188 and row["maxerr"] <= 1e-7 and row["wire"] <= 1e-9
    failures = []
    if not aged["passed"]:
        failures.append("age")
    if row["bytes"] > 16 * 2**20 or row["elapsed"] > 180:
        failures.append("budget")
    for i, k in enumerate(("axis", "rotor", "repair", "future")):
        assert sim["lessons"][i]["role"] == k
        assert abs(row["skills"][i] - sim["lessons"][i]["learnt"]) < 1.0e-8
        if i < 2 and row["skills"][i] > 0.035:
            failures.append(k)
    seen = []
    for i, (case, test) in enumerate(zip(row["scenes"], sim["scenes"], strict=True)):
        assert case["name"] == test["key"] and case["index"] == test["methods"]["real"]["index"]
        assert abs(case["actual"] - test["methods"]["real"]["cost"]) < 1e-9
        assert abs(case["minimum"] - test["minimum"]) < 1e-9
        if i == 1 and row["skills"][2] > 0.035:
            failures.append("repair")
        if i == 4 and row["skills"][3] > 0.035:
            failures.append("future")
        if i == 1 and not (sim["code_changed"] and sim["image_changed"]):
            failures.append("stationary dispatch")
        if i < 2 and case["index"] != case["ideal"]:
            failures.append(case["name"] + ".sign")
        failures.extend(case["name"] + "." + reason for reason in case["fail"])
        if i >= 2:
            seen.append(
                int(np.count_nonzero(np.array(test["physical"]) < test["physical"][case["index"]]))
                + 1
            )
    assert row["passed"] or failures
    return dict(
        life=row["name"],
        j=row["model"],
        d=row["domain"],
        b=row["owner"],
        ok=not failures,
        first=failures[0] if failures else None,
        failures=failures,
        rank=seen,
        average_regret=float(np.mean([s["regret"] for s in row["scenes"][2:]])),
        benefit=gains(sim),
    )


def main(ages, dock):
    old = read(ages / "receipt.json")["result"]["rows"]
    series = read(dock / "receipt.json")["result"]["rows"]
    controls = read(Path("checks.out"))
    cases = [episode(a, b, c) for a, b, c in zip(old, series, controls, strict=True)]
    assert len(cases) == 128
    shape = (32, 2, 2)
    assert list(np.ndindex(shape)) == [(x["j"], x["d"], x["b"]) for x in cases]
    passed = np.array([x["ok"] for x in cases]).reshape(shape)
    perfect = int(passed.all((1, 2)).sum())
    groups = passed.sum(0)
    worst = int(passed.sum((1, 2)).min())
    total = int(passed.sum())
    gate = bool(total >= 122 and groups.min() >= 30 and worst >= 3 and perfect >= 28)
    indices = np.random.default_rng(54000011).integers(0, 32, size=(65536, 32))
    stats = {}
    for mode, delta in LIMITS.items():
        scores = np.array([x["benefit"][mode] for x in cases]).reshape(shape)
        pairs = scores.mean((1, 2))
        strata = scores.mean((0, 2))
        mean = float(pairs.mean())
        pos = int((pairs > 0).sum())
        pval = upper(pos, 0.5)
        ci = np.quantile(pairs[indices].mean(1), [0.025, 0.975])
        accept = bool(pval <= 0.05 / len(LIMITS) and mean >= delta and strata.min() > 0)
        stats[mode] = dict(
            mean=mean,
            positive=pos,
            probability=pval,
            threshold=delta,
            classes=strata.tolist(),
            ci=ci.tolist(),
            j=pairs.tolist(),
            passed=accept,
        )
    effects = all(v["passed"] for v in stats.values())
    return dict(
        cases=cases,
        stats=stats,
        count=total,
        slices=groups.tolist(),
        worst=worst,
        starts=perfect,
        lcb=lower(perfect),
        ability=gate,
        effects=effects,
        passed=gate and effects,
    )


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[2]), Path(sys.argv[3])), allow_nan=False))
