# Growing a shared stream

A larger instance is a candidate. Never overwrite a live session or move the
optimizer implicitly. Preserve the original weights, schema and event boundary
until an application has admitted the new version.

```python
import torch
from ipom import CommonReason, Kernel, Replication

k = Kernel(6, hidden=8, rank=3, seed=1, dtype=torch.float64)
p = CommonReason(6, 3, 1, 2, seed=2, dtype=torch.float64)
o = torch.tensor([[1.0, -1.0, 0.0]], dtype=torch.float64)
u = torch.tensor([[0.5]], dtype=torch.float64)
h = p(k, o, u).state.detach()
move = Replication(6, 4, noise=0.65, seed=3)
g, q = move.kernel(k), move.bridge(p)
before = p(k, o, u, h)
after = q(g, o, u, move.lift(h))
torch.testing.assert_close(after.value, before.value)
torch.testing.assert_close(after.state, move.lift(before.state))
```

The map repeats a group of channels along its last axis. RMS normalization,
gating and elementwise affine recurrence commute with replication in real
arithmetic. Each row of a matrix is divided among input copies. Output
columns and biases are repeated separately within each logical group. The
gate and value halves, left and right controls, and response and context must
remain distinct. The public input and output dimensions stay fixed.

Optional noise sums to zero over the copies of a given input row at each
output column. It changes derivatives off the repeated subspace, allowing
copies to learn different roles. It preserves the transition on the subspace
up to floating-point error. With no noise, symmetry can persist under
identical gradients and optimizer histories. Growth by itself provides no
guarantee about new skills, old skills after training, or resource limits.

Lift all live carries from the same source cut. Compare old-coordinate
derivatives through the embedding. The mean projection `contract` is a left
inverse only on the embedded subspace. It cannot roll back arbitrary training.
The map applies to the residual-affine-v1 profile and compatible bridges.
Reject incompatible profiles and reseal checkpoints after an explicit
migration. No parameter or optimizer buffer aliases its original here.
