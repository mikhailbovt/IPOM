# Learning a new law on a shared response grid

A family can exhibit a wide range of actions while the responses to a
standard set of experiments occupy a small linear subspace. In this case
a shared map learned **before** seeing the individual laws can reduce their
storage. The individual learner needs observations, not an existing model.

## Example

```python
import torch
from ipom import BasisLearner, OutsideBasis

grid = torch.linspace(-1, 1, 50, dtype=torch.double)[:, None]
design = torch.cat((torch.ones_like(grid), grid, grid.square(), grid.sin()), dim=1)
public = torch.cat((grid + grid.sin(), grid - grid.sin(), grid), dim=1)

learner = BasisLearner.fit(
    grid,
    design,
    public,
    capacity=3,
    cutoff=1e-10,
    tolerance=1e-9,
    penalty=1e-5,
)
local = learner.acquire(grid, 0.3 * grid + grid.sin())
assert learner.basis.rank == 2
prediction = learner.basis(design[:4], local)
assert prediction.shape == (4, 1)
try:
    learner.acquire(grid, grid.square())
except OutsideBasis:
    pass
else:
    raise AssertionError("unsupported response accepted")
```

A design can contain the output of a shared neural transition. For example,
use `LocalMap.design(local.bind(kernel, observation, command))`. Freeze the
feature version over the lifetime of the basis.

## Why it works

Each column of the calibration table is one permitted response on the
same ordered grid. The leading left singular vectors give an orthonormal
frame U. The learner solves one augmented QR problem with design D and
target U. Denote the result by B. Each individual outcome Y supplies
coordinates Z = UᵀY. At execution the order is (Dₙₑw B) Z.

For fixed D and positive regularization λ, the ridge solution is linear
in the target. If Y = U Z, then Ridge(D, Y) = B Z in exact arithmetic.
With residual R = Y − U Z, the weight error in the Frobenius norm is at
most ‖R‖ / (2√λ). This follows from maximizing σ / (σ² + λ) over the
singular values of D. New inputs, rounding and composition may amplify the
error. Passing on the calibration grid alone gives no generalization guarantee.

## Ownership and failure

* Supply matrices on CPU with one row per experiment. Design and responses
  use the same floating type. All coordinates returned in one call share
  a version boundary. The rank cutoff is relative to the leading singular
  value. A second check bounds the relative Euclidean residual **per column**.
  Unsupported calibration or outcomes raise `OutsideBasis`. Handle this failure
  explicitly. Enlarging the shared subspace requires recalibration and a new
  version of every dependent law.
* Serve only `learner.basis.to_bytes()` and the individual coordinate pages.
  Restore the shared map with `ResponseBasis.restore(raw, expected=pin)`.
  Store each page digest alongside the basis identity at the time of acquisition.
  The caller must verify that binding before constructing `Coordinates` from a page.
* Save `learner.to_bytes()` separately for later acquisition. Use
  `BasisLearner.restore(side, expected=side_pin, basis=basis)`. Also retain
  the original grid or a reproducible source. Preserve both pins in the
  application manifest. The frame, grid and original evidence cost storage.
  Every region depends on the calibration evidence as well as its own training
  data. Revoking a calibration source invalidates all such dependents.
* The shared deployment map costs design width times rank. Each law costs
  rank times output width. Learning additionally holds a frame with grid
  length times rank entries. Include the calibration, SVD and QR workspace,
  page metadata and the shared map in cost comparisons. A small number of
  active laws may be cheaper with direct readouts.
