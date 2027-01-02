# A shared causal kernel

[IPOM](../README.md) / [Architecture](architecture.md) / [API](api.md)

`Kernel` accepts dense observations and requests in a shared coordinate system. The
caller owns each private carry. Two participants can share ten tensors and keep
different histories. Streaming speech, an order book and a motion controller can
use different bridges and output widths.

## Carry a partial stream

```python
import torch
from ipom import Kernel

k = Kernel(48, rank=16, hidden=96, seed=127)
events = torch.randn(4, 35, 48)
mask = torch.ones(4, 35, dtype=torch.bool)
mask[0, 9:13] = False
prefix = k(events[:, :11], valid=mask[:, :11])
suffix = k(events[:, 11:], valid=mask[:, 11:], state=prefix.state)
whole = k(events, valid=mask)
torch.testing.assert_close(suffix.state, whole.state)
torch.testing.assert_close(suffix.values, whole.values[:, 11:])
```

For an input row x, normalize by the root mean square with an added 1e-5
under the square root. Split the expanded row into two halves and gate the
second by SiLU of the first. Project this product back to the input width and
add x to obtain z. Two further projections of z produce a sigmoid decay and
a write. The next carry is their diagonal affine action on the current carry.
Normalize the sum of z and the new carry to obtain the readout. A false mask
bit makes the transition an identity. Readouts at such positions still include
the local residual. Exclude them explicitly when computing a token loss.

The default serial scan fixes the calculation order. The optional
`scan="associative"` groups affine operations in parallel, so floating-point
rounding may differ. `k.trace(events)` returns the full readout and all
intermediate carries.

For a batch of B streams of width D, the returned `k(events).state` uses
B × D numbers of tensor storage even after a long chunk. Keeping gradients
attached also keeps the training graph alive. Use `torch.no_grad()` for
inference. When selecting an **interior** boundary from a full trace, take
`trace[:, t].detach().clone()` for an independent inference copy. A
contiguous slice can still point into a larger allocation.

## Bind a request to an observation

```python
from ipom import CommonReason

ports = CommonReason(48, observed=4, requested=3, outputs=2, seed=28)
stock = torch.tensor([[6.0, 2.0, 4.0, 1.0]])
request = torch.tensor([[0.0, 1.0, 0.0]])
binding = ports(k, stock, request)
assert binding.value.shape == (1, 2)
assert binding.detail().shape == (1, 144)
```

Common runs the projected observation through K. Its message is added to the
projected request. The second transition uses the carry from the first.
Reason reads both outputs in order and projects their concatenation through
a bounded nonlinearity. A final bridge produces the requested width. The
optional detail view explicitly joins the two readouts and the bounded state.
It costs three times the kernel width per item.

The example uses random parameters. A request alone needs training to acquire
meaning. Supplying one K to several bridges lets gradients from their respective
losses meet on the same tensors. Their parameters and private carries stay separate.
No call commits an action to a shared workspace.

## Hold one reading fixed across requests

```python
offers = torch.eye(3).unsqueeze(0)
options = ports.alternatives(k, stock, offers)
assert options.value.shape == (1, 3, 2)
assert options.state.shape == (1, 3, 48)
```

An observation shaped `[..., observed]` and an optional initial carry
`[..., kernel.carry_width]` have the same leading dimensions. Requests add an axis just
before their final dimension. With A alternatives, the first transition runs
once per observation and the second runs A times. Each output has the same
leading dimensions followed by A and its feature width. Gradients from
siblings add at the shared context, including gradients into the initial carry.

Keep the carry that belongs to the selected request if the application calls
for continuation. Use the ordinary call for alternatives with different
observations or initial carries. The alternative call materializes its
outputs, including the repeated Common representation. It saves transition
work but can still cost more time or memory for small menus. Changed matrix
dimensions can alter floating-point rounding. Check close decisions on the
deployment path. [Measure both calls](../benchmarks/README.md#one-observation-many-requests)
or see [learning from all outcomes](credit.md).

## Save and restore

`dict(k.weights.items())` returns live parameter references. Make detached copies
when saving. `Kernel.from_tensors(weights)` validates and copies an entire
`residual-affine-v1` mapping. Each of its five linear maps has a matrix and a bias. The input,
hidden and rank dimensions follow from the expand and flow matrices.
`ports.install(tensors)` validates a bridge snapshot before copying its contents.
The application must retain its feature order and units.

The legacy `NativeCore` token profile has a different normalization and residual
path. Use the matching constructor for each profile. The functions here accept
float32 and float64. A different input precision casts the working coefficients
on that call while preserving gradient flow to the original parameters.
Changing precision can change decisions near a boundary.

## One working copy per inference

A long double precision rollout may repeatedly convert the same frozen float32
model. `Kernel.promote()` prepares its ten double precision tensors once. The kernel
object, public parameters, checkpoint and the dtype of the original weights stay
the same. A separate bridge is still responsible for its own arithmetic.

```python
import torch
from ipom import Kernel

kernel = Kernel(48).eval().requires_grad_(False)
events = torch.randn(8, 64, 48, dtype=torch.float64)
with torch.no_grad(), kernel.promote():
    prefix = kernel(events[:, :19])
    suffix = kernel(events[:, 19:], state=prefix.state)
# The host may use the result after the context has exited successfully.
result = suffix.state
```

This optional path requires a versioned float32 kernel in evaluation mode, frozen
parameters, disabled gradients, and float64 inputs. Create the model outside
`torch.inference_mode()`. Keep the scope synchronous and single-owner. Do not
start asynchronous work, mutate parameters or change module configuration inside
it. Finish one promotion before entering the next. Different threads use their own
contexts. The wider tensors are released on exit, including exceptions. A copied
context cannot keep those tensors alive after exit.

Read the result only after successful scope exit. If the model changes, discard
the calculation. Normal writes are checked through PyTorch version counters
during calls and the original parameter identities, versions, layout and storage
addresses are checked on exit. Direct writes through raw storage, foreign code
or `.data` bypass revision tracking and violate the ownership contract. A failed
scope releases its working set. The owner is responsible for restoring any changes
it made to the master.

For P float32 numbers the master needs 4P bytes and the scope temporarily needs
8P additional bytes. Device allocator reservations, inputs, hidden states and
thread overhead are separate. For short requests the conversion and validation
can cost more than the saved work. Keep ordinary calls for training and measure
your own requests before enabling promotion.
