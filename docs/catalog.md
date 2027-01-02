# When a descriptor can also do work

Take a regional map with two groups of input coordinates. On any vector
`(u, v)` its response is `u @ P + v @ Q`. If the router already sees the
response to unit probes of the first group, those probes reveal P exactly.
Use each coefficient of P once, with a small table of norms for ranking.
Keep Q in a separate archive and fetch it on demand.

Use this layout **only when the router is allowed to see P in full**.
The words public and private describe placement within one trusted application.
Neither the catalog nor a digest implements access control. Keep identity,
allowed calls, names, provenance and supported versions in your application.
Never place confidential responses or future labels in a public descriptor.

## Fit and serve

```python
from hashlib import sha256
from io import BytesIO

import torch
from ipom import Estimate, SplitCatalog, SplitOperator

g = torch.Generator().manual_seed(71)
x = torch.randn(32, 6, dtype=torch.double, generator=g)
y = torch.randn(32, 3, dtype=torch.double, generator=g)
law = SplitOperator.fit(x[:, :2], x[:, 2:], y, penalty=0.001)
calibration = Estimate(torch.eye(6, dtype=x.dtype), 32, 0.001)
archive = BytesIO()
catalog = SplitCatalog.build(archive, [law], calibration=calibration)
raw = catalog.to_bytes()
pin = sha256(raw).hexdigest()  # Persist with the trusted application manifest.
loaded = SplitCatalog.restore(raw, expected=pin)
choice = loaded.select(torch.ones(1, 6, dtype=x.dtype), 1).slots[0]
private = loaded.page(choice).fetch(archive)
assert torch.equal(loaded.apply(choice, x, private), law(x))
```

The example uses an identity calibration and reads a verified page directly.
In a routed application, use `Matcher.calibrate` on permitted observations
and pass each `page(slot)` to [Pager.install](paging.md). In the handler,
call `catalog.apply(slot, x, weights[region])`. It checks the tensor's shape,
device and dtype. Its caller owns the binding from a verified page to a slot.
A shortlist never grants permission to call a region.

## Numeric and storage contract

* Training minimizes squared error plus the penalty times both squared
  Frobenius norms. Block elimination includes the cross term between u and v.
  The resulting normal equations can lose accuracy on ill-conditioned data.
  Test against augmented QR in the target precision. Both training and
  `SplitOperator(x)` are differentiable. The serving table owns detached copies.
* All slots use the same dimensions and dtype on CPU. Query rows are mapped
  by the calibration, normalized and compared by cosine similarity. Each
  candidate takes its highest score. Exact ties preserve slot order. Applying
  the normalization after the dot product can change the ordering of nearly
  tied scores compared with a normalized descriptor matrix.
* A prefix limit caps candidate slots for this query. Keep retired slots
  outside selection by rebuilding an index over eligible entries. The table
  records the full P, its cached norms and a calibration in `tensor_bytes`.
  `reference_bytes` counts the binary page hashes. Also budget the serialized
  header, version metadata, registry, live tensors and temporary score matrix.
* One Q page has a 16-byte header plus its tensor payload. Slots are fixed
  width, with sparse offset overrides for replacements. Call `replace` on
  the same append-only archive in an exclusive writer. It returns a new
  catalog. Flush the archive and validate the new catalog before publishing
  the new manifest with a fresh regional version. Retain old entries while
  old readers exist. Recover the last committed manifest after an interruption.
  The application owns locking, durability and cleanup of abandoned tails.
