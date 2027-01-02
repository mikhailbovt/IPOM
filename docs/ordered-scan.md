# Choosing a CPU recurrence

`Kernel`, `KernelStack`, `KernelStack.step` and `CommonReason` accept an optional
`scan`. The recurrent law is the same at every position, including a masked
position with multiplier one and drive zero. One forward step computes
`new_state = gate * old_state + drive`. A masked feature can still reflect the
local input through the residual connection.

| Argument | Execution | Trade-off |
| --- | --- | --- |
| `"serial"` | Per-step indexing in PyTorch | Reference and default. Differentiating many slices can be expensive. |
| `"unbound"` | Split both time axes once in PyTorch | Same evaluation order. One gradient assembly per split. |
| `"associative"` | Parallel prefix composition | Different rounding and more work. Check errors on your data. |
| A `NativeScan` instance | Ordered loop in a locally compiled library | CPU float32 and float64. Copies strided inputs if needed. |

```python
import torch
from ipom import KernelStack

model = KernelStack(32, 2)
stream = torch.randn(3, 41, 32)
prefix, carry = model(stream[:, :17], scan="unbound")
suffix, last = model(stream[:, 17:], state=carry, scan="unbound")
loss = suffix.square().mean() + last.square().mean()
loss.backward()
```

## Optional local build

Use a trusted GNU C++17 toolchain on a private path. The wheel contains the
source file. Importing the package does not execute a build. The following
function takes an absolute, previously unused directory and the absolute path
of a trusted compiler. Supply a digest verified by the operator.

```python
from pathlib import Path
from ipom import NativeScan, build_scan


def local_scan(folder: Path, compiler: Path, compiler_sha256: str) -> NativeScan:
    build = build_scan(folder, compiler=compiler, expected=compiler_sha256)
    return NativeScan(build.library, expected=build.digest)
```

Pass the returned object as `scan=` to the same methods. Keep the build manifest
and choose the library again explicitly after a restart. A loaded library runs
with the privileges of this process. Only the application owner should control
the compiler, its dependencies, the build directory and the expected digest.
Never obtain those from inputs, model weights or the journal. Keep the library
in place for the lifetime of the process. Windows may lock it until exit.

The reverse loop propagates a running adjoint from the last step to the first.
It stores the two output derivatives and one carry. The higher-order path
uses differentiable PyTorch operations. Verify numerical agreement, peak
memory, training time and end-to-end latency for your own workload. In
particular the CPU backend is for ordinary dense eager tensors. It does not
provide a GPU kernel, a compiler integration, a batching rule or forward AD.
See [CudaScan](cuda.md) for the separate device implementation.
