# Withdrawing a fast association

A later write depends on the prediction available when it arrives. That is
why subtracting an old correction can leave its influence in a new answer.
Run [the two-observation example](../examples/withdrawal.py) with
`python examples/withdrawal.py`. With the first observation removed, the
second starts from zero. The answer to the first key changes to −0.6, then
to 0 when the second observation expires.

## Pick a contract

- Use `delta_update` for a differentiable, ordered update of an explicit
  matrix. Keep the state yourself, including the lifetime of any input.
- Use `KeyMemory` for a small set of orthogonal codes with explicit absence.
- Use `AssociationWindow` for an ordered set of independently observed
  vectors that may have overlapping keys, expire or be withdrawn.
- Use [AssociationStream](#continuous-input) for a longer log with a strict
  sequence number and a limit on simultaneous live measurements.

`AssociationWindow(owner, keys=..., values=..., capacity=..., batch=1,
alpha=0.0, eta=1.0, dtype=torch.float64, block=1)` starts at tick 0 with a zero map.
Give each owner a separate instance and a single writer. Keys and values
are finite CPU tensors of shapes `[batch, keys]` and `[batch, values]`.
All lanes share the time and source schedule. Use float32 or float64, 1–16
lanes, widths 1–64 and 1–4096 total writes. The worst-case sum of live
tensor sizes must fit 256 MiB. Leave room for heads, graphs, copies and
allocator overhead beyond that. Keep key norms at most 1 and value
coordinates in [−1,1]. The rates satisfy 0 ≤ η ≤ 1 − α ≤ 1.

- `write(source, key, value, at=t, until=u)` accepts the pair for t ≤ time < u.
  Ticks are nonnegative 63-bit integers. Equal ticks keep insertion order.
- `advance(t)`, `matrix(at=t)` and `read(key, at=t)` drop expired writes
  before returning. Reads return the current prediction. `sources` lists
  live identifiers at `clock`. No background clock runs between calls.
- `withdraw(source, at=t)` removes a live pair and its decay. An expired or
  unknown source raises `KeyError`. Invalid requests leave the clock unchanged.
  Once used, the name and its slot remain occupied until a new window starts.
  Use `remaining` to plan a new lifetime. Old instances can still contain
  earlier answers. A withdrawal does not edit already published data.
- `storage()` reports logical bytes of live key/value pairs, unique affine
  products and the constant matrix, plus the number of unique products.
- `to_bytes()` saves pairs, names, deadlines, positions and configuration.
  `AssociationWindow.restore(raw, owner=..., expected=...)` checks a trusted
  SHA-256 digest and owner and rebuilds the tree. Load the exact pin from
  an authorized publication. A hash computed from untrusted bytes by the
  reader cannot authenticate them or detect rollback.

## Continuous input

`AssociationStream` uses the same tensor configuration and update law as
`AssociationWindow`. The distinction is the identity of a measurement.
Assign each source a unique increasing position in one trusted log.
Positions may have gaps. An accepted position closes all preceding positions
permanently, even if its own measurement later expires.

```python
import hashlib
import torch
from ipom import AssociationStream

bank = AssociationStream("meter", keys=2, values=1, capacity=2)
key = torch.tensor([[1.0, 0.0]], dtype=torch.double)
value = torch.tensor([[0.25]], dtype=torch.double)
bank.write(4, key, value, at=1, until=3)
bank.write(7, key.flip(1), value, at=2, until=8)
bank.write(9, key, -value, at=3, until=12)
assert bank.sources == (7, 9)
assert bank.read(key, at=3).item() == -0.25
bank.withdraw(9, at=4)
assert bank.latest == 9 and bank.remaining == 1
raw = bank.to_bytes()
pin = hashlib.sha256(raw).hexdigest()  # Retain this at the trusted publisher.
restored = AssociationStream.restore(raw, owner="meter", expected=pin)
assert restored.latest == 9 and restored.sources == (7,)
```

Positions are nonnegative signed 64-bit integers. Ticks can repeat. The caller
owns the link from positions to source records. When a late label becomes
eligible, validate its original question and give the new event a fresh
position. Keep a single owner, representation version and log per stream.
Replaying an observation under a fresh identity would count it twice.

- `remaining` counts free **live** slots. `slots` counts physical positions
  including those awaiting reclamation. If all positions are used, the next
  write builds a replacement tree over the survivors in arrival order.
  Allow memory for both trees during this step. The earlier runtime bounds
  apply to the size of each tree.
- A full live set raises `OverflowError` without moving the clock. Deliberate
  eviction belongs to the application. Repacking costs a full tree rebuild
  and may change the last bits of a result through regrouping.
- The active tree never stores an unbounded list of spent identities.
  Snapshots still require an independently trusted reference and source log.
  These limits exclude caller-held graphs, snapshots and underlying evidence.

## Which history is reconstructed?

For a fixed key k and value v one delta step is

```text
A' = (1 − α) A + η (v − A k) kᵀ = A R + B
R  = (1 − α) I − η k kᵀ
B  = η v kᵀ
```

Two successive segments combine as (R₁R₂, B₁R₂ + B₂). This associative
product preserves the ordering of observations. Missing leaves act as the
identity. A fresh root gives the map for exactly the surviving pairs, up
to floating-point regrouping. No matrix inverse is required. The output
is an associative estimate. Overlapping pairs can still interfere.

For the default tree with capacity N, key width k and value width v, editing a leaf costs up to
O((k³ + vk²) log N) operations per lane. A tick expiring m writes may
trigger m such edits. Reading costs O(vk). For n active leaves the tree
retains at most 2n − 1 distinct products of size k² + vk, plus the raw
pairs and one decay matrix. An unindexed replay instead uses O(nvk)
work per reconstruction and needs the pairs. Choose based on the number
of edits and widths. Saving a compact snapshot moves work to restoration.

Keep autograd enabled throughout a differentiable sequence. Excluding a
write disconnects it from future reads provided other inputs do not depend
on it. Previously returned values keep their own graphs. Snapshots and
process boundaries detach gradients.

**Causal boundary.** The caller must validate observations, owners, clocks
and authorization before using this local structure. If a later key, value,
or choice of action depended on a withdrawn source, replay of the same
later data is insufficient. Withdraw the dependent records as well or
obtain fresh measurements. In a [personal journal](life.md), published
versions and their evidence remain subject to journal invalidation rules.
Do not use a local edit to reactivate a suspended region.

## Optional segment representation

For a high ratio of retained products to input bytes, choose `block=32`
when starting a window. The integer range is 1–64. At most one leaf product
is stored per block of consecutive slots. With capacity N and block size b,
at most 2 ceil(N/b) − 1 affine products remain. Empty blocks take no tensor
storage. The original observations are needed for later edits. Loading a
snapshot keeps the same block size and the same order of operations.
The original one-slot format remains version 1. Larger blocks use version 2.

Each edit solves a triangular system for the changed block, then updates
its ancestors. Several expirations in one block at a single tick trigger
one solve. This trades work per write for less retained state. The custom
reverse pass saves the active pairs by reference and repeats the solve.
Test gradients and latency in the actual application. The representation
can still have large temporary tensors, especially for short keys and very
large blocks. No claim about memory on accelerators follows from this API.

For m surviving rows of keys K and values V, start with d = 1 − α.
Let u and w be the m powers of d from exponent 0 to m−1, in forward
and reverse order. Products uK and wK scale rows. Set Mᵢⱼ = η dⁱ⁻¹⁻ʲ
for i > j and zero elsewhere. Define L = I + M ⊙ (K Kᵀ).
Solve Lᵀ Z = wK. The segment has

```text
R = dᵐ I − η (uK)ᵀ Z
B = η Vᵀ Z
```

In the reverse pass let U and T be incoming derivatives for R and B.
Solve L P = η (V T − (uK) U). The derivative through **L** uses
G = −M ⊙ (Z Pᵀ). The two gradients are

```text
∂K = −η u(Z Uᵀ) + wP + (G + Gᵀ)K
∂V = η Z Tᵀ
```

The diagonal of L is one, including at d = 0. The implementation never
divides by d. Different block sizes can round differently. Compare to an
ordered reference with tolerances appropriate to the input and precision.
