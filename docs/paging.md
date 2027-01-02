# Choosing and waking passive regions

Use a separate descriptive index and tensor archive when only a few regions
run per request. A cheap shortlist can be wrong. The program must still
check the selected versions, contracts, permissions and closure costs.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from ipom import Access, Allowance, Call, Change, Matcher, Page, Pager, Region, Schema, Session

with TemporaryDirectory() as folder:
    path = Path(folder) / "body"
    with path.open("xb") as stream:
        card = Page.append(stream, torch.eye(2, dtype=torch.double) * 3)
    schema = Schema("position", 2, "m", "floor")
    owner = Session(
        "pair",
        {
            "sensor": Access("part", schema, readers=("affine",), observed=True),
            "out": Access("part", schema, writers=("affine",)),
        },
    )
    cache = Pager(owner, path, Allowance(active=1, bytes=1024))
    spec = Region("affine", "v1", {"x": schema}, {"y": schema})
    cache.install(spec, card, lambda data, h, pages: Change({"y": data["x"] @ pages["affine"]}))
    index = Matcher({"affine": torch.tensor([1.0, 0.0])})
    owner.observe("sensor", torch.tensor([[1.0, 2.0]], dtype=torch.double), source="reading")
    name = index.select(torch.tensor([[0.9, 0.1]]), count=1).names[0]
    call = Call(name, {"x": "sensor"}, {"y": "out"})
    pending, traffic = cache.prepare([call])
    assert traffic.read_bytes == card.size
    pending.commit()
    assert owner.read("out").tolist() == [[3.0, 6.0]]
    _, warm = cache.prepare([call])
    assert warm.read_bytes == 0
```

For homogeneous regions with private carries and a frozen shared stack,
[compare separate and grouped proposals](groups.md). Both paths use the
same archive and admission rules.

## What is charged

Pages are finite CPU tensors in one caller-managed archive. Each descriptor
binds offset, shape, precision and a digest. Record descriptors with the exact
region contracts and versions in a trusted manifest. A digest alone cannot
establish authorship. Keep published archives immutable. A resident hit uses
the validated in-memory version. Changing the file requires a new publication.

The pager checks the union of requested regions and their transitive hard
dependencies. Each distinct active key counts once, including shared tables.
Functions receive owned copies of only their dependencies and their own page.
The declared logical allowance covers all retained page payloads, one extra
active payload for views, and four times the largest active encoded page for
decoding. It is checked even for warm calls. Tensor framework overhead,
application activations, private state, index metadata, OS caches and
concurrent processes must be budgeted separately. Traffic records distinguish
logical reads from latency and do not claim physical disk access.

## Lifecycle

Run with pure synchronous inference functions. A passive region has no
unobserved timer transitions. Its H remains with the session across eviction.
Use the same pager for an alternative by passing `branch=owner.imagine(...)`.
No weights are published by a preview. On replacement, dependents must be
admitted again and the matcher rebuilt. Call `prune()` after external revocation
to release retired pages. A failed archive read cannot publish or invoke
the proposed round. It can leave previously verified pages warm.

`Matcher.calibrate` fits a linear map from measured queries to normalized
response descriptors. `Matcher.select` considers the best cosine similarity
over the rows of the query for each distinct candidate. Equal scores retain
insertion order. The index performs a dense descriptor scan and stable sort.
It does not optimize a joint utility over possible dependencies. Validate the
result downstream, including alternatives when the best candidate is too costly.
