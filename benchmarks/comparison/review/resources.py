"""Check the observed products and parameter budgets without the model or torch."""

import json
from math import prod
from pathlib import Path


def verify(x):
    method, w = x["method"], x["width"]
    if method == "ipom":
        # K is used twice, with shared parameters, for both heads.
        k = 7 * w * (w + 1)
        size = k + 3 * w * w + 14 * w + 8
        active = size
    elif method == "mono":
        size = 14 * w * (w + 1) + 30 * w + 14
        active = size
    elif method.startswith("moe"):
        h = 10 if method == "moe_total" else 18
        dense = 16 * w + 8 + 2 * (4 * w * w + 12 * w + 4)
        mlp = (2 * w + 1) * h + w
        size = dense + 8 * mlp
        active = dense + 4 * mlp
        assert [sum(z) for z in x["routes"]] == [288, 288, 32, 32, 256, 256]
    else:
        drives = 4 if method == "ssm" else 3
        size = 16 * w + 8 + 2 * ((5 + drives) * w**2 + (8 + drives) * w)
        active = size
    assert x["count"] == size == sum(x["params"].values())
    assert active == x["nominal"] and 0 < x["nonzero"] <= size
    assert method.startswith("moe") == bool(x["routes"])
    result = {}
    for key in ("forward", "backward"):
        observed = sum(prod(t["shape"]) * t["repeat"] for t in x["terms"] if t["stage"] == key)
        assert observed and observed % 16 == 0, (method, observed)
        result[key] = observed // 16
    assert result["forward"] == x["forward"], (method, w, result, x["forward"])
    return dict(method=method, width=w, size=size, active=active, nonzero=x["nonzero"], **result)


rows = json.loads(Path("geometry.out").read_bytes())
assert len(rows) == 24
table = {}
for series, widths in (("size", [24, 20, 18, 18, 18, 18]), ("work", [33, 37, 33, 42, 39, 32])):
    analysis = []
    for key, width in zip(
        ("ipom", "mono", "transformer", "moe_total", "moe_active", "ssm"), widths, strict=True
    ):
        subset = [item for item in rows if item["method"] == key and item["series"] == series]
        assert [item["seed"] for item in subset] == [1425201, 1425202]
        a, b = map(verify, subset)
        assert a["width"] == width and all(a[k] == b[k] for k in a if k != "nonzero")
        a["nonzero"] = [a["nonzero"], b["nonzero"]]
        analysis.append(a)
    native = analysis[0]
    for item in analysis:
        item["budget"] = (
            item["active" if item["method"] == "moe_active" else "size"] / native["size"]
        )
        item["linear"] = item["forward"] / native["forward"]
        item["both"] = (item["forward"] + item["backward"]) / (
            native["forward"] + native["backward"]
        )
    table[series] = analysis
quality = max(abs(x["budget"] - 1) for x in table["size"]) <= 0.08
quality = quality and max(abs(x["linear"] - 1) for x in table["work"]) <= 0.03
print(json.dumps(dict(results=table, passed=quality)))
