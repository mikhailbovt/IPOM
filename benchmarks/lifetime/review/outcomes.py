"""Recreate thresholds, paired units, exact tails and strata directly from trial evidence."""

import json
import math
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import numpy as np


def load(file):
    return json.loads(Path(file).read_bytes())


def indexed(rows):
    pairs = {row["name"]: row for row in rows}
    assert len(rows) == len(pairs) == 128
    return pairs


def tail(k):
    # Build a binomial row with Pascal additions, independently of factorial routines.
    r = [1]
    for _ in range(32):
        r = [a + b for a, b in zip([0, *r], [*r, 0], strict=True)]
    return Fraction(sum(r[k:]), 2**32)


def audit(old, active):
    age = indexed(load(old / "receipt.json")["result"]["rows"])
    dock = indexed(load(active / "receipt.json")["result"]["rows"])
    physical = indexed(load("checks.out"))
    assert set(age) == set(dock) == set(physical)
    limits = dict(
        cut=0.02,
        reason=0.02,
        request=0.02,
        reverse=0.02,
        stale=0.02,
        short=0.004,
        hidden=0.008,
        shuffle=0.008,
        other=0.002,
        hold=0.03,
        nearest=0.03,
    )
    completed = set()
    data = defaultdict(lambda: defaultdict(list))
    for name, row in dock.items():
        q = physical[name]
        j = row["model"]
        d = row["domain"]
        t = row["owner"]
        assert name == f"owner{j:02d}{d}{t}" and (q["model"], q["domain"], q["twin"]) == (j, d, t)
        assert age[name]["passed"]
        assert len(q["lessons"]) == 4 and len(row["scenes"]) == len(q["scenes"]) == 5
        accepted = (
            max(row["skills"]) <= 0.035
            and q["image_changed"]
            and q["code_changed"]
            and row["bytes"] <= 16777216
            and row["elapsed"] <= 180.0
        )
        for place, (a, b) in enumerate(zip(row["scenes"], q["scenes"], strict=True)):
            u = b["physical"]
            k = b["methods"]["real"]["index"]
            assert k == a["index"] == b["predicted"].index(min(b["predicted"]))
            assert abs(u[k] - a["actual"]) <= 1.0e-9
            legal = (
                a["forecast"] <= 0.055
                and a["regret"] <= 0.01
                and (place >= 2 or k == u.index(min(u)))
            )
            accepted = accepted and legal
            # Reconstruct each cost from the action index, not from a difference column.
            if place < 2:
                continue
            group = (j, d, t)
            data["hidden"][group].append(math.fsum(u) / 4 - u[k])
            for mode in ("short", "shuffle", "other"):
                data[mode][group].append(u[b["methods"][mode]["index"]] - u[k])
            for mode in ("request", "stale", "reverse", "reason", "cut"):
                data[mode][group].append(
                    b["methods"][mode]["error"] - b["methods"]["real"]["error"]
                )
        for lesson in q["lessons"]:
            for mode in ("hold", "nearest"):
                data[mode][(j, d, t)].append(lesson[mode] - lesson["learnt"])
        if accepted:
            completed.add(name)
    # Finish all alternative counts before opening the proposed summaries.
    strata = [[sum(v.endswith(f"{d}{b}") for v in completed) for b in range(2)] for d in range(2)]
    counts = [sum(v.startswith(f"owner{j:02d}") for v in completed) for j in range(32)]
    boot = np.random.Generator(np.random.PCG64(54000011))
    draws = boot.integers(32, size=32 * 65536)
    # Counts of whole-cluster draws yield the bootstrap dot product in another order.
    groups = np.arange(len(draws)) // 32
    weights = np.bincount(32 * groups + draws, minlength=32 * 65536).reshape(-1, 32) / 32
    rows = {}
    maxdelta = 0.0
    for mode, per_owner in data.items():
        assert len(per_owner) == 128
        clusters = defaultdict(list)
        families = defaultdict(list)
        for (j, d, _t), seq in per_owner.items():
            assert len(seq) == (4 if mode in ("hold", "nearest") else 3)
            clusters[j] += seq
            families[d] += seq

        def average(seq):
            return math.fsum(seq) / len(seq)

        a = [average(clusters[j]) for j in range(32)]
        d = [average(families[k]) for k in range(2)]
        wins = sum(y > 0.0 for y in a)
        probability = tail(wins)
        b = sorted((weights @ np.asarray(a)).tolist())

        def percentile(h, b=b):
            where = h * (len(b) - 1)
            i = int(where)
            return b[i] + (where - i) * (b[i + 1] - b[i])

        low, high = percentile(0.025), percentile(0.975)
        rows[mode] = dict(
            j=a,
            classes=d,
            mean=average(a),
            positive=wins,
            ci=[low, high],
            probability=float(probability),
            threshold=limits[mode],
            passed=bool(min(d) > 0 and average(a) >= limits[mode] and probability * 220 <= 1),
        )

    report = load("primary.out")
    assert set(report["stats"]) == set(limits) == set(rows)
    for k, result in rows.items():
        proposed = report["stats"][k]
        assert result["positive"] == proposed["positive"] and result["passed"] == proposed["passed"]
        for key in ("j", "classes", "ci", "mean", "probability", "threshold"):
            err = float(np.max(np.abs(np.asarray(result[key]) - proposed[key])))
            maxdelta = max(maxdelta, err)
            assert err <= 1.0e-11
    k = counts.count(4)
    assert sum(counts) == len(completed) == report["count"] and report["starts"] == k
    assert report["slices"] == strata and report["worst"] == min(counts)
    assert {v["life"] for v in report["cases"] if v["ok"]} == completed
    lcb = report["lcb"]
    if k:
        row = [1.0]
        for _ in range(32):
            row = [p * (1 - lcb) + q * lcb for p, q in zip([*row, 0.0], [0.0, *row], strict=True)]
        assert abs(sum(row[k:]) - 0.05) < 1.0e-12
    else:
        assert lcb == 0.0
    accept = bool(
        len(completed) >= 122 and min(map(min, strata)) >= 30 and min(counts) >= 3 and k >= 28
    )
    scope = all(r["passed"] for r in rows.values())
    assert (
        report["ability"] == accept
        and report["effects"] == scope
        and report["passed"] == (accept and scope)
    )
    assert (
        tail(0) == 1
        and tail(32) == Fraction(1, 2**32)
        and tail(23) * 220 > 1
        and tail(24) * 220 <= 1
    )
    return dict(lives=len(dock), effects=len(rows), passed=report["passed"], maxerror=maxdelta)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[2]), Path(sys.argv[3])), allow_nan=False))
