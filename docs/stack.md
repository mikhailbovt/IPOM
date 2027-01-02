# Multiple layers and one-step continuation

A `KernelStack` composes independent copies of the residual-affine kernel.
The output at each tick of one layer becomes the input to the next. Every
layer has its own parameters, initialized from a distinct seed. All layers
share the same activity mask. Each lane has a separate carry in each layer.

```python
import torch
from ipom import KernelStack

net = KernelStack(width=32, depth=4, seed=12, dtype=torch.float64)
x = torch.randn(2, 19, 32, dtype=torch.float64)
with torch.no_grad():
    whole = net(x)
    first = net(x[:, :18])
    end = net.step(x[:, 18], state=first.state)
    torch.testing.assert_close(end.values, whole.values[:, 18])
    torch.testing.assert_close(end.state, whole.state)
assert whole.state.shape == (4, 2, 32)
```

Forward expects inputs of shape [batch, time, width]. The optional
boolean mask is [batch, time]. For `step`, omit the time dimension from
both arguments. An inactive lane keeps its carry. Its residual output
may still depend on the current input. Exclude it from a supervised
loss if appropriate.

For depth L and width w, the full-rank profile has 7 L w (w + 1) trainable
scalars including biases. A continuation requires L B w carry values for
B lanes, plus the active model, input cursor, identity and any application
state. Training also retains activations, adjoints and optimizer state.
Calling the model again with the same parameters does not create new
parameters. Incrementing depth does.

Keep the entire parametrization and the carry bound to the same snapshot.
No automatic migration takes place when depth, width, normalization or
representation changes. The sequential and associative scan modes can
differ in floating-point order. Check the tolerance at the actual scale.

## Use the same layers across regions

[Run the two-bridge example](../examples/depth.py) with `python examples/depth.py`.
The regional view wraps the existing stack. It registers the same parameters.
Give the optimizer only one copy of those parameters.

```python
shared = net.regional()
carry = shared.pack(first.state)  # [2, 128]
again = shared(x[:, 18:], state=carry)
torch.testing.assert_close(shared.unpack(again.state), end.state)
```

For width W and L layers, `shared.carry_width` is L × W. Slice
`state[:, i*W:(i+1)*W]` is the previous state of level i. The `pack` and
`unpack` methods can return views. Clone before mutating either layout.
The `CommonReason` and `Endpoint` interfaces use this flat shape for their
private states. Their visible feature width remains W. The endpoint interacts
with the last W entries of its previous state when decoding a message, and
all layers advance from their own previous states.

Pass the regional view to `Package.kernel(shared, version)` and use
`Schema(..., width=shared.carry_width, ...)` for private regional carries.
The `regional-stack-v1` declaration pins layer order, depth, width and every
coefficient. Only full-width, full-rank layers with independent storage and one
common floating-point type are supported. The raw `KernelStack` and a lone
`Kernel` have different contracts. Even a depth-one regional stack has a
different package identity from the corresponding `Kernel`.

The ordinary package embeds the entire stack in a single block. Its encoded
size must fit the 256 MiB codec limit. Restore only under a matching engine
and a verified manifest. Check [deployment](manifest.md) for the trust boundary.
A [layer store](storage.md) can keep larger stacks outside the image when
each individual level fits the block limit. Every session still needs RAM
for all materialized levels.
