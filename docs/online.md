# Learn a local map one observation at a time

A regional head may receive a stream of measurements, lose access to earlier
rows, and still need to learn from the next observation. `OnlineRidge` solves a
regularized least-squares problem for that head. The features can come directly
from `CommonReason`. Every lane owns one map. Each call appends the same number
of measurements to each lane.

```python
from hashlib import sha256
import torch
from ipom import OnlineRidge

x = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]], dtype=torch.float64)
y = torch.tensor([[[2.0], [3.0], [5.0]]], dtype=x.dtype)
learner = OnlineRidge.empty(2, 1, penalty=0.01)
learner = learner.update(x[:, :2], y[:, :2])
packet = learner.to_bytes()
ref = sha256(packet).hexdigest()

# A reader gets ref from the trusted publication that owns this snapshot.
state = OnlineRidge.restore(packet, expected=ref)
state = state.update(x[:, 2:], y[:, 2:])
prediction = state.predict(x[:, 2:])
assert state.count == 3
assert abs(prediction.item() - 5.0) < 0.02
```

Use `[batch, rows, features]` and `[batch, rows, outputs]` floating tensors.
Use the same dtype, device, coordinates and feature extractor throughout.
A read before the first measurement raises an error. The scalar penalty must be
positive. Calling `update` twice on a row gives it twice the weight. Validate
evidence and deduplicate event IDs in the owner before learning.

## Choose measurements before their outcomes are available

Suppose a controller must choose between two actions with features `a` and
`b` in the *same* state. The quantity of interest is the difference between
their predicted effects. Give the planner a row `a - b` for each such pair.
Supply only candidates and goals visible at decision time. Never use withheld
test observations to design the measurements.

```python
import torch
from ipom import OnlineRidge

prior = OnlineRidge.empty(2, 1, penalty=1.0)
options = torch.tensor([[[0.0, 8.0], [1.0, 0.0], [5.0, 0.0]]], dtype=torch.float64)
permitted = torch.tensor([[True, True, False]])
contrast = torch.tensor([[[2.0, 0.0]]], dtype=options.dtype)
plan = prior.plan_probes(options, contrast, count=1, available=permitted)
assert plan.indices.tolist() == [[1]]
assert plan.gains.item() == 2.0
assert prior.count == 0
assert abs(plan.risks[0, -1].item() - 2.0) < 1e-12
```

The first option has the largest permitted feature norm. It tells us nothing
about the first coordinate. The second halves the variance of the contrast.
Recheck permissions before execution. Commit a prediction, obtain a real
observation, then call `update` on the selected row and its measured target.

For candidate rows [B, N, d] and contrast rows D [B, M, d], the optional mask
[B, N] must permit at least K = `count` distinct indices per lane. The plan
reports indices and conditional gains [B, K], and risks [B, K+1] starting
before the first observation. With G = (RᵀR)⁻¹ the risk is tr(DGDᵀ). Adding
a measurement x reduces this by ‖DGx‖² / (1 + xᵀGx). The greedy plan takes
the first maximum and repeats on a private QR factor. Its inputs include no
targets. Equal rows at different indices represent distinct possible events.

The risk describes a linear model per output with independent unit noise and
prior precision λI. It cannot measure feature bias, predict a regime change
or guarantee an optimal sequence. Evaluate realized error separately. Choosing
a row is discrete. Gradients of scores are conditional on the selected indices.
The main scratch costs per lane and step are a d × d factor, whitened rows
and an N × M score product. A gradient tape can retain all K steps.

## Share a budget across regions

Early probes can be nearly collinear. With `cover_above=v`, the greatest
remaining observation variance xᵀGx takes priority when it exceeds v. The
reported risk still describes the contrast. Use a threshold in the noise
units of your model. The default leaves this override disabled.

When two regions contribute independently to a shared decision, express their
contrasts in common downstream units. A scalar coupling multiplies the contrast
before planning. For each region pass the risk curve including the prior. One
decision pays for a complete batch, even if the chosen row differs by lane.

```python
import torch
from ipom import allocate_practice

# A lens requires two measurements to resolve a coupled direction.
curves = {"lens": torch.tensor([[10.0, 9.0, 1.0]]), "trim": torch.tensor([[5.0, 2.0]])}
allocation = allocate_practice(curves, budget=2)
assert dict(allocation.counts) == {"lens": 2, "trim": 0}
assert allocation.spent == 2 and allocation.after == 6.0
```

Use `curves[name] = plan.risks` and execute only the assigned prefix. Apply
observations to the owner that proposed them. Replan when an input, coupling,
permission or skill changes. A zero allocation grants no evidence and changes
no skill. This function leaves actual permissions and state with the caller.

The discrete solver minimizes summed risk exactly over these proposed prefixes.
Each measurement costs one unit unless specified in `costs`. Ties prefer lower
spending, then smaller count tuples in sorted region order. The solver moves
detached curves to CPU. For R regions, budget B and at most K measurements per
region it considers at most R(B+1)(K+1) combinations and stores count tuples
for at most B+1 reachable prices per layer. Pricing dependent observations as
independent can misallocate work. A better unproposed order may exist.

## What survives a restart

Let X and Y be all observed rows and write B for the fitted coefficients. In
exact arithmetic the upper triangle R and transformed observations Z satisfy

```text
RᵀR = XᵀX + λI
RᵀZ = XᵀY
 RB = Z
```

Start from √λ I and zero. A thin QR factorization of the old R stacked over the
next design block gives the next R. Multiply the old Z and the new targets by
the transpose of the same Q. Fix the sign of each diagonal entry in R, applying
the same row signs to Z. This is the square-root form of recursive least squares.
It preserves the minimizing coefficients. A residual norm, original examples and
per-event provenance cannot in general be reconstructed from this pair.

For d features and m outputs a CPU continuation encodes d(d+1)/2 + dm floating
values per lane, plus framing and shared metadata. Working memory includes the
dense upper factor, QR workspace and any live gradient graph. For inference only,
`weights()` materializes d × m values per lane. These alone cannot resume the
same learning process. Use `detached()` to release gradient history at an
intentional boundary and `to_bytes()` for checkpointing. Autograd does not cross
a serialized checkpoint. Different block schedules can round differently.

A feature change can invalidate the entire factor even when shapes match. Pin
the kernel, bridge, observation schema, target and permission scope in the
owning application. If evidence is revoked, retire derived state and replay the
still-authorized records or explicitly drop the capability. The digest checks
byte identity. The caller supplies the trusted digest and access decision.

Use [fast associations](../src/ipom/associative.py) for a bounded immediate
adjustment to a key. Use this learner when the objective is a fitted local
linear readout and the quadratic feature cost is acceptable. Measure prediction
quality and memory at the intended horizon. A short raw history can be smaller.

## Preserve an observable effect

Two actuators share a load. Changing the relative response of the drives
should preserve their total effect under balanced motion. Represent a joint
command by one row with a column for each drive. The two outputs may change
individually. Their sum on the protected command must remain fixed.

```python
from hashlib import sha256

import torch
from ipom import ProtectedReadout

base = torch.tensor([[[1.0], [1.0]]], dtype=torch.double)
balanced = torch.tensor([[[1.0, 1.0]]], dtype=torch.double)
initial = ProtectedReadout(base, balanced, penalty=0.01, tolerance=1.0e-10)
options = torch.tensor([[[2.0, 2.0], [1.0, -1.0], [1.0, 0.0]]], dtype=torch.double)
plan = initial.plan_probes(options, options[:, 1:2], count=1)
assert plan.indices.item() == 1
measured = torch.tensor([[[0.6]]], dtype=torch.double)
candidate = initial.update(options[:, 1:2], measured)
assert torch.allclose(candidate.predict(balanced), initial.predict(balanced))
assert candidate.predict(options[:, 1:2]).item() > 0.59
blob = candidate.to_bytes()
pin = sha256(blob).hexdigest()
loaded = ProtectedReadout.restore(blob, expected=pin)
assert torch.equal(loaded.weights(), candidate.weights())
```

The CPU profile takes tensors with leading batch dimensions. Each lane
has base coefficients B of shape [features, outputs] and protected rows H
of shape [obligations, features]. Both are frozen copies. Project each new
design row into the null space of H, fit the residual relative to B by
online ridge regression and project the fitted correction before applying it.
This solves a regularized least-squares problem with a fixed linear constraint.
The tolerance bounds absolute changes in the actual protected predictions.
It does not constrain changes outside the protected span. Test other outcomes
and authorize any publication separately.

The planner projects the candidate probes and contrasts through the same
operator. If even one lane cannot supply the requested number of useful
probes, the plan fails with `ValueError`. A full-rank obligation leaves no
directions to learn. A candidate exceeding tolerance raises
`FloatingPointError`. Each successful update returns a new readout. Gradients
can pass through new observations. A restart detaches the graph.

When the future workload is unclear, use
`plan = initial.plan_coverage(options, count=3, available=permitted)`.
The first available maximum of projected observation variance wins at
each step. The reported risk sums the variances in a unit basis for the
permitted changes. The method requires no hand-written parametrization
of that subspace. Its criterion depends on the units of each feature.
For example, rescaling a feature also changes the meaning of the isotropic
penalty. Planning never consumes an observation. Exclude previously
purchased rows in the next permission mask if repeat measurements are
unavailable. Use `plan_probes` when a particular set of downstream
contrasts matters.

Nonzero protection rows are scaled to unit maximum absolute coordinate
before a singular value decomposition. Rank uses the largest singular value
times the larger matrix dimension times machine epsilon. Very nearly
dependent rows and small gains are numerically ambiguous. Use double
precision, inspect `protected_rank` and check the task in the intended
units. A restored checkpoint requires the same projection bytes. A change
of processor, linear algebra implementation or thread count can require
explicit revalidation. Keep the pinned evidence and the version of the
feature map with your deployment.

The projection and the square-root state each use quadratic working space
in the original feature width. The reference and protected rows also
occupy memory. The application must check that the protected obligations
are still valid and that queries arise from the same feature map. Rebuild
when an obligation is withdrawn. Measurements already used to construct a
reference must be handled in its provenance as well.
