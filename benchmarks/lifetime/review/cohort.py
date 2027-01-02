# Isolated workers set the import path before loading dependencies.
# ruff: noqa: E402
"""Check all owners in the requested cohort, including paired queries."""

import json
import sys
from pathlib import Path

site, reviewers, equations, count = sys.argv[1:]
sys.path[:0] = [site, reviewers, equations]
from owner_history import challenge, check

if __name__ == "__main__":
    listing = json.loads(Path("public/spec.json").read_bytes())
    expected = int(count)
    assert expected in (4, 128)
    assert len(listing) == expected and len({q["seed"] for q in listing}) == expected
    rows = []
    for item in listing:
        row = check(item)
        challenge(row, item)
        rows.append(row)
    for i in range(0, len(listing), 2):
        a, b = listing[i : i + 2]
        assert (
            a["model"] == b["model"]
            and a["pair"] == b["pair"]
            and a["twin"] == 0
            and b["twin"] == 1
        )
        for d in a["days"]:
            pa, pb = [Path("public") / q["name"] / f"questions{d}.npy" for q in (a, b)]
            assert pa.read_bytes() == pb.read_bytes()
    print(json.dumps(dict(rows=rows, passed=all(row["passed"] for row in rows)), allow_nan=False))
