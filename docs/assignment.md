# Routing distinct requests

A request can contain several roles. The highest scoring members of a catalog
may all respond to the same role. `Matcher.assign` instead matches a different
member to each row. Its best option maximizes the sum of the calibrated cosine
similarities, with a deterministic order under ties.

```python
import torch
from ipom import Matcher

public = {
    "heater": torch.tensor([1.0, 0.0]),
    "induction": torch.tensor([1.0, 0.1]),
    "cooler": torch.tensor([0.7, 1.0]),
}
match = Matcher(public)
allocation = match.assign(torch.eye(2), per_query=2, budget=4)
assert allocation.best.names == ("heater", "cooler")
```

For q requests at most q members are needed in each row to find an optimum.
At most q−1 higher-ranked members can already be taken by others. Enumeration
costs q to the power q. Use this exact search only for small coalitions.
`per_query` limits alternative sets. The best injection is always included.

If permitted observations of a whole sequence are available, call
`allocation.screen(predictor, observed, budget=...)` to evaluate every order of
each alternative with an inexpensive public approximation. The callback
receives tuples of names and returns a tensor shaped
`[number of orders, examples, coordinates]`. Budget at least
`len(allocation.options) * factorial(q) * q` transitions per example.
Reordering demonstrations, reusing stale descriptions or measuring on the
test set can invalidate the selection.

Screening offers a suggestion only. Track the source and revision of each
description, projection and demonstration. Check real outcomes and ambiguity
with `infer_in_session` before retaining an executable program. Independently
enforce data access and page budgets. Charge the approximation, calibration
and temporary tensors even when no full member is loaded.

## Measured responses

Use `MeasuredCatalog` when each descriptor should be the result of an actual
regional computation on a common stimulus. The keys are producer names. The
values name public response addresses. Every response needs the same schema
and exactly the current probes as ancestors. The index flattens each response
in batch order, so the order and meaning of those probes matter.

```python
import torch
from ipom import Access, Call, Change, MeasuredCatalog, Region, Schema, Session

drive = Schema("drive", 2, "V", "fixture")
spot = Schema("position", 2, "mm", "fixture")
ports = {
    "stimulus": Access("calibration", drive, ("east", "north"), observed=True),
    "x": Access("first", spot, writers=("east",)),
    "y": Access("second", spot, writers=("north",)),
}
s = Session("station", ports)
for name, transform in (("east", lambda x: x), ("north", lambda x: x.flip(1))):
    s.install(
        Region(name, "v1", {"input": drive}, {"point": spot}),
        lambda fields, h, apply=transform: Change({"point": apply(fields["input"])}),
    )
s.observe("stimulus", torch.tensor([[1.0, 0.0]], dtype=torch.double), source="pulse")
s.run(
    Call("east", {"input": "stimulus"}, {"point": "x"}),
    Call("north", {"input": "stimulus"}, {"point": "y"}),
)
index = MeasuredCatalog(s, ("stimulus",), {"east": "x", "north": "y"})
tasks = torch.eye(2, dtype=torch.double)
result = index.assign(tasks, per_query=2, budget=4)
assert result.best.names == ("east", "north")
s.revoke("pulse")
try:
    index.select(tasks, 1)
except RuntimeError:
    pass
else:
    raise AssertionError("withdrawn result still usable")
```

You can pass a fitted `Matcher.calibrate` estimate as the fourth argument.
Use an open session or a live draft. Rebuild the index on a new draft, on
reopening a life or after changing any response. Unrelated updates may
proceed. The index keeps a weak reference to the session. Retain the session
until the last query. `index_bytes` counts its floating point index and
calibration. Budget the response storage, probes, metadata and regional work
separately.

A ranking is advisory and has no publication rights. A saved shortlist is a
historical result. Revalidate it before making a decision. When a live
conclusion depends on these responses, bind the addresses in
`index.addresses` as explicit read roles in the decision round. This keeps
the evidence in the conclusion's lineage. An application must still check
that its calibration and test stimuli discriminate the actual capabilities.
Use ordinary `Matcher` for descriptors supplied by a separate trusted registry.
